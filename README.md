# gpuUnifiedMemory

To run, compile using: nvcc hw4-heat-template-1.cu -o hw4 -lcublas -lcusparse

Add the following optional parameters to the end if desired:
" -DPREFETCH_MEMORY": The program will prefetch unified memory to the CPU and GPU before it needs to be there
" -DMEASURE_FLOPS": In addition to other info the program will measure and print timing information, including effective FLOP/s
" -PREFETCH_NVTX_TEST": Adds an nvtx range around starting before the first prefetch and ending after the timestep for loop.

Then run with: ./hw4 1024 10000
Where 1024 is dimX and 10000 is the number of timesteps (change these to other integer values if desired).

For a list of used commands for profiling, refer to:
https://colab.research.google.com/drive/1B1rw8epEar7K6wmNTr0AGiGbH2pjj4so?usp=sharing
