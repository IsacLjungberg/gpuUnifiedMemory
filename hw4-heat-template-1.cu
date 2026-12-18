#include <cuda_runtime_api.h>
#include <math.h>
#include <stdlib.h>
#include <sys/time.h>
#include <cusparse_v2.h>
#include <cublas_v2.h>
#include <thrust/device_ptr.h>
#include <thrust/sequence.h>
#include <nvtx3/nvToolsExt.h>

#define gpuCheck(stmt)                                               \
  do {                                                               \
      cudaError_t err = stmt;                                        \
      if (err != cudaSuccess) {                                      \
          printf("ERROR. Failed to run stmt %s\n", #stmt);           \
          break;                                                     \
      }                                                              \
  } while (0)

#define CUDA_CHECK(call) do {                                 \
    cudaError_t err = (call);                            \
    if (err != cudaSuccess) {                            \
        std::fprintf(stderr, "CUDA error: %s (%s:%d)\n", \
                     cudaGetErrorString(err), __FILE__, __LINE__); \
        std::exit(1);                                    \
    }                                                    \
} while (0)

// Macro to check the cuBLAS status
#define cublasCheck(stmt)                                            \
  do {                                                               \
      cublasStatus_t err = stmt;                                     \
      if (err != CUBLAS_STATUS_SUCCESS) {                            \
          printf("ERROR. Failed to run cuBLAS stmt %s\n", #stmt);    \
          break;                                                     \
      }                                                              \
  } while (0)

// Macro to check the cuSPARSE status
#define cusparseCheck(stmt)                                          \
  do {                                                               \
      cusparseStatus_t err = stmt;                                   \
      if (err != CUSPARSE_STATUS_SUCCESS) {                          \
          printf("ERROR. Failed to run cuSPARSE stmt %s\n", #stmt);  \
          break;                                                     \
      }                                                              \
  } while (0)


struct timeval t_start, t_end;
void cputimer_start(){
  gettimeofday(&t_start, 0);
}
void cputimer_stop(const char* info){
  gettimeofday(&t_end, 0);
  double time = (1000000.0*(t_end.tv_sec-t_start.tv_sec) + t_end.tv_usec-t_start.tv_usec);
  printf("Timing - %s. \t\tElasped %.0f microseconds \n", info, time);
}

// Initialize the sparse matrix needed for the heat time step
void matrixInit(double* A, int* ArowPtr, int* AcolIndx, int dimX,
    double alpha) {
  // Stencil from the finete difference discretization of the equation
  double stencil[] = { 1, -2, 1 };
  // Variable holding the position to insert a new element
  size_t ptr = 0;
  // Insert a row of zeros at the beginning of the matrix
  ArowPtr[1] = ptr;
  // Fill the non zero entries of the matrix
  for (int i = 1; i < (dimX - 1); ++i) {
    // Insert the elements: A[i][i-1], A[i][i], A[i][i+1]
    for (int k = 0; k < 3; ++k) {
      // Set the value for A[i][i+k-1]
      A[ptr] = stencil[k];
      // Set the column index for A[i][i+k-1]
      AcolIndx[ptr++] = i + k - 1;
    }
    // Set the number of newly added elements
    ArowPtr[i + 1] = ptr;
  }
  // Insert a row of zeros at the end of the matrix
  ArowPtr[dimX] = ptr;
}

int main(int argc, char **argv) {
  printf("Starting");

  int device = 0;            // Device to be used
  int dimX;                  // Dimension of the metal rod
  int nsteps;                // Number of time steps to perform
  double alpha = 0.4;        // Diffusion coefficient
  double* temp;              // Array to store the final time step
  double* A;                 // Sparse matrix A values in the CSR format
  int* ARowPtr;              // Sparse matrix A row pointers in the CSR format
  int* AColIndx;             // Sparse matrix A col values in the CSR format
  int nzv;                   // Number of non zero values in the sparse matrix
  double* tmp;               // Temporal array of dimX for computations
  size_t bufferSize = 0;     // Buffer size needed by some routines
  void* buffer = nullptr;    // Buffer used by some routines in the libraries
  int concurrentAccessQ;     // Check if concurrent access flag is set
  double zero = 0;           // Zero constant
  double one = 1;            // One constant
  double norm;               // Variable for norm values
  double error;              // Variable for storing the relative error
  double tempLeft = 200.;    // Left heat source applied to the rod
  double tempRight = 300.;   // Right heat source applied to the rod
  cublasHandle_t cublasHandle;      // cuBLAS handle
  cusparseHandle_t cusparseHandle;  // cuSPARSE handle
  cusparseSpMatDescr_t Adescriptor;   // Mat descriptor needed by cuSPARSE

  // Read the arguments from the command line
  dimX = atoi(argv[1]);
  nsteps = atoi(argv[2]);

  // Print input arguments
  printf("The X dimension of the grid is %d \n", dimX);
  printf("The number of time steps to perform is %d \n", nsteps);

  // Get if the cudaDevAttrConcurrentManagedAccess flag is set
  gpuCheck(cudaDeviceGetAttribute(&concurrentAccessQ, cudaDevAttrConcurrentManagedAccess, device));

  // Calculate the number of non zero values in the sparse matrix. This number
  // is known from the structure of the sparse matrix
  nzv = 3 * dimX - 6;

  //@@ Insert the code to allocate the temp, tmp and the sparse matrix
  //@@ arrays using Unified Memory

  cputimer_start();

  CUDA_CHECK(cudaMallocManaged(&temp, dimX * sizeof(double)));
  CUDA_CHECK(cudaMallocManaged(&tmp, dimX * sizeof(double)));

  // The A matrix holds only the non-zero values
  CUDA_CHECK(cudaMallocManaged(&A, nzv * sizeof(double)));
  // The AColIndx has one entry per non-zero value, describing what column it is on
  CUDA_CHECK(cudaMallocManaged(&AColIndx, nzv * sizeof(int)));
  // The ARowPtr is compressed: It doesn't describe the row of every non-zero value, directly,
  //but instead describes it through where in the arrays of values and columns each row starts
  //and ends
  CUDA_CHECK(cudaMallocManaged(&ARowPtr, (dimX + 1) * sizeof(int)));
  
  cputimer_stop("Allocating device memory");

  #ifdef PREFETCH_NVTX_TEST
    nvtxRangePushA("Prefetch test region");
  #endif

  #ifdef PREFETCH_MEMORY
  // Check if concurrentAccessQ is non zero in order to prefetch memory
  if (concurrentAccessQ) {
    cputimer_start();
    //@@ Insert code to prefetch A asynchronously to CPU

    // Defines the location of the CPU through defining that its a host type, i.e. the host CPU, and the index
    //of the device if there are several, i.e. 0 (the first CPU) (doesn't matter here because there's only one
    //host)
    cudaMemLocation cpuLocation = {cudaMemLocationTypeHost, 0};

    // Asyncronously makes it so that the pages storing A are located on the cpu when the cpu wants to
    //write to them. The 0 is the flags argument, which does nothing because its 0, but it has to be there
    CUDA_CHECK(cudaMemPrefetchAsync(A, nzv * sizeof(double), cpuLocation, 0));
    CUDA_CHECK(cudaMemPrefetchAsync(AColIndx, nzv * sizeof(int), cpuLocation, 0));
    CUDA_CHECK(cudaMemPrefetchAsync(ARowPtr, (dimX + 1) * sizeof(int), cpuLocation, 0));
    CUDA_CHECK(cudaMemPrefetchAsync(temp, dimX * sizeof(double), cpuLocation, 0));
    CUDA_CHECK(cudaMemPrefetchAsync(tmp, dimX * sizeof(double), cpuLocation, 0));

    cputimer_stop("Prefetching GPU memory to the host");
  }
  #endif

  // Initialize the sparse matrix
  cputimer_start();
  matrixInit(A, ARowPtr, AColIndx, dimX, alpha);
  cputimer_stop("Initializing the sparse matrix on the host");

  //Initiliaze the boundary conditions for the heat equation
  cputimer_start();
  memset(temp, 0, sizeof(double) * dimX);
  temp[0] = tempLeft;
  temp[dimX - 1] = tempRight;
  cputimer_stop("Initializing memory on the host");

  #ifdef PREFETCH_MEMORY
  if (concurrentAccessQ) {
    cputimer_start();
    //@@ Insert code to prefetch A asynchronously to the GPU

    // Like the cpu prefetch, but slightly different. Use GPU 0, i.e. the first one if
    //there are multiple
    cudaMemLocation gpuLocation = {cudaMemLocationTypeDevice, 0};

    CUDA_CHECK(cudaMemPrefetchAsync(A, nzv * sizeof(double), gpuLocation, 0));
    CUDA_CHECK(cudaMemPrefetchAsync(AColIndx, nzv * sizeof(int), gpuLocation, 0));
    CUDA_CHECK(cudaMemPrefetchAsync(ARowPtr, (dimX + 1) * sizeof(int), gpuLocation, 0));
    CUDA_CHECK(cudaMemPrefetchAsync(temp, dimX * sizeof(double), gpuLocation, 0));
    CUDA_CHECK(cudaMemPrefetchAsync(tmp, dimX * sizeof(double), gpuLocation, 0));

    cputimer_stop("Prefetching GPU memory to the device");
  }
  #endif

  //@@ Insert code to create the cuBLAS handle
  cublasCheck(cublasCreate(&cublasHandle));

  //@@ Insert code to create the cuSPARSE handle
  cusparseCheck(cusparseCreate(&cusparseHandle));

  //@@ Insert code to set the cuBLAS pointer mode to CUSPARSE_POINTER_MODE_HOST
  cusparseCheck(cusparseSetPointerMode(cusparseHandle, CUSPARSE_POINTER_MODE_HOST));

  //@@ Insert code to call cusparse api to create the mat descriptor used by cuSPARSE
  cusparseCheck(cusparseCreateCsr(
    //Pointer to descriptor
    &Adescriptor, 
    //Dimensions and number of non-zero values
    dimX, dimX, nzv,
    //Pointers to data location
    ARowPtr, AColIndx, A,
    //Indices of rows are int32
    CUSPARSE_INDEX_32I,
    //Indices of columns are int32
    CUSPARSE_INDEX_32I,
    //Indices start at 0
    CUSPARSE_INDEX_BASE_ZERO,
    //Type of values, real 64 bit double
    CUDA_R_64F
  ));


  //@@ Insert code to call cusparse api to get the buffer size needed by the sparse matrix per
  //@@ vector (SMPV) CSR routine of cuSPARSE

  // Create descriptors for the vectors because we need those as arguments, not the vectors themselves
  cusparseDnVecDescr_t tempDescr, tmpDescr;
  cusparseCheck(cusparseCreateDnVec(&tempDescr, dimX, temp, CUDA_R_64F));
  cusparseCheck(cusparseCreateDnVec(&tmpDescr, dimX, tmp, CUDA_R_64F));

  cusparseCheck(cusparseSpMV_bufferSize(
    cusparseHandle,
    // Tells cusparse to use the matrix without transposing it
    CUSPARSE_OPERATION_NON_TRANSPOSE,
    // Inputs and outputs of the multiplication of form y = alpha * A * x + beta * y. Beta is 0
    //to make the part of the equation after the + sign 0 
    &one, Adescriptor, tempDescr, &zero, tmpDescr,
    // Numbers are real 64 bit doubles
    CUDA_R_64F,
    // Use default algorithm
    CUSPARSE_SPMV_ALG_DEFAULT,
    // Output size to bufferSize
    &bufferSize
  ));

  //@@ Insert code to allocate the buffer needed by cuSPARSE
  CUDA_CHECK(cudaMallocManaged(&buffer, bufferSize));

  #ifdef MEASURE_FLOPS
    double sparseMulTime = 0;
    struct timeval sparseMulTimeStart, sparseMulTimeEnd; 
  #endif

  // Perform the time step iterations
  for (int it = 0; it < nsteps; ++it) {
    //@@ Insert code to call cusparse api to compute the SMPV (sparse matrix multiplication) for
    //@@ the CSR matrix using cuSPARSE. This calculation corresponds to:
    //@@ tmp = A * temp

    #ifdef MEASURE_FLOPS
      cudaDeviceSynchronize();
      gettimeofday(&sparseMulTimeStart, 0);
    #endif

    cusparseCheck(cusparseSpMV(
      //Same arguments as buffer size calc, since its the same matrix multiplication, except
      // we use buffer instead of calculating the buffer size
      cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
      &one, Adescriptor, tempDescr,
      &zero, tmpDescr,
      CUDA_R_64F,
      CUSPARSE_SPMV_ALG_DEFAULT,
      buffer
    ));

    #ifdef MEASURE_FLOPS
      cudaDeviceSynchronize();
      //both full seconds and microseconds
      gettimeofday(&sparseMulTimeEnd, 0);
      sparseMulTime += (sparseMulTimeEnd.tv_sec - sparseMulTimeStart.tv_sec) + 
        (sparseMulTimeEnd.tv_usec - sparseMulTimeStart.tv_usec) * 1e-6;
    #endif

    //@@ Insert code to call cublas api to compute the axpy routine using cuBLAS.
    //@@ This calculation corresponds to: temp = alpha * tmp + temp

    // Computes y = alpha * x + y, where y is overwritten with the result
    // 1 and 1 are stepsizes for stepping through x and y, so 1 means
    //"Use every element"
    cublasCheck(cublasDaxpy(cublasHandle, dimX, &alpha, tmp, 1, temp, 1));

    //@@ Insert code to call cublas api to compute the norm of the vector using cuBLAS
    //@@ This calculation corresponds to: ||temp||

    // Norm of temp. 1 is still stepsize
    cublasCheck(cublasDnrm2(cublasHandle, dimX, temp, 1, &norm));

    // If the norm of A*temp is smaller than 10^-4 exit the loop
    if (norm < 1e-4)
      break;
  }

  #ifdef PREFETCH_NVTX_TEST
    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePop();
  #endif

  #ifdef PREFETCH_MEMORY
    printf("Run with memory prefetching\n");
  #else
    printf("Run without memory prefetching\n");
  #endif

  #ifdef MEASURE_FLOPS
    // For each non-zero value we do one multiplication and one addition, so two floating point operations, 
    //i.e. number of flops = nzv * 2
    printf("Sparse matrix mul time: %.3f ms total, %.3f us per step, (%d steps) %.2f MFLOP/s\n",
         sparseMulTime * 1e3, sparseMulTime / nsteps * 1e6, nsteps,
         2.0 * nzv * nsteps / sparseMulTime / 1e6);
  #endif

  // Calculate the exact solution below to compute the relative error of the approximation
  thrust::device_ptr<double> thrustPtr(tmp);
  thrust::sequence(thrustPtr, thrustPtr + dimX, tempLeft, (tempRight - tempLeft) / (dimX - 1));

  // Calculate the relative approximation error:
  one = -1;
  //@@ Insert the code to call cublas api to compute the difference between the exact solution
  //@@ and the approximation
  //@@ This calculation corresponds to: tmp = -temp + tmp

  double minusOne = -1.0f;
  cublasCheck(cublasDaxpy(cublasHandle, dimX, &minusOne, temp, 1, tmp, 1));

  //@@ Insert the code to call cublas api to compute the norm of the absolute error
  //@@ This calculation corresponds to: || tmp ||

  cublasCheck(cublasDnrm2(cublasHandle, dimX, tmp, 1, &norm));

  error = norm;
  //@@ Insert the code to call cublas api to compute the norm of temp
  //@@ This calculation corresponds to: || temp ||

  cublasCheck(cublasDnrm2(cublasHandle, dimX, temp, 1, &norm));

  // Calculate the relative error

  //Commented out prints to measure unnormed error and norm
  //printf("Error unnormalized: %f\n", error);
  //printf("The norm is: %f\n", norm);
  error = error / norm;
  printf("The relative error of the approximation is %f\n", error);

  //@@ Insert the code to destroy the mat descriptor
  cusparseCheck(cusparseDestroySpMat(Adescriptor));
  cusparseCheck(cusparseDestroyDnVec(tempDescr));
  cusparseCheck(cusparseDestroyDnVec(tmpDescr));

  //@@ Insert the code to destroy the cuSPARSE handle
  cublasCheck(cublasDestroy(cublasHandle));

  //@@ Insert the code to destroy the cuBLAS handle
  cusparseCheck(cusparseDestroy(cusparseHandle));


  //@@ Insert the code for deallocating memory
  CUDA_CHECK(cudaFree(temp));
  CUDA_CHECK(cudaFree(tmp));
  CUDA_CHECK(cudaFree(A));
  CUDA_CHECK(cudaFree(AColIndx));
  CUDA_CHECK(cudaFree(ARowPtr));
  CUDA_CHECK(cudaFree(buffer));

  return 0;
}
