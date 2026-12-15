# nvloom

Nvloom is a set of tools designed to scalably test MNNVL fabrics. It consists of a library and command-line tool.

**Disclaimer: nvloom is still in active and early development. All interfaces might be subject to change in the future.**

## library

The purpose of the library is to simplify integrating MNNVL testing into an application.

Mininium requirements:
- CUDA 13.0
- 580 driver
- MPI
- C++17
- Cmake 3.20
- Boost.program_options 1.74

There are two ways to integrate the library into an application

### .so file

The library can be built as a shared library.

`cd library && cmake . && make`

This will build `libnvloom.so` which can be linked from the application.

The `library` directory can be added to the build system as an include directory.

### source code

Alternatively, the libray source code can be added to an application.

Files `allocators.cpp`, `kernels.cu` and `nvloom.cpp` (and c) need to be added to the build system, along with all the headers.

### library entry point

In the application, including `nvloom.h` will include all necessary headers.

### library design

Can be found in library/README.md.

## command line tool

While the library is designed to be integrated into a multitude of projects, for ease of use a sample command line interface is provided to get started.

Tests are grouped into suites for ease of use.

Current suites:
1. `pairwise` - typical O(n^2), one pair at a time testing
2. `fabric-stress` - testcases where every single GPU is writing/reading to/from some other GPU at the same time
3. `all-to-one` - testcases where multiple GPUs access memory on a single GPU
4. `rack-aware-all-to-one` - testcases where multiple GPUs access memory on a single representative GPU per rack
5. `multicast` - multicast benchmarks
6. `egm` - typical O(n^2) pairwise testing for EGM
7. `gpu-to-rack` - for each GPU bandwidth is measured against a constant number of peer GPUs. Those GPUs are selected in a randomized manner. Median is reported. If one GPU has a slower connection to the fabric, it will show up on all its benchmarks, but it should have minimal impact on measurement of other GPUs. This is designed to replicate data from typical pairwise benchmarks, but in linear runtime.
8. `rack-to-rack` - this suite focuses on benchmarking rack-to-rack communication, pushing as many simultaneous copies as possible
9. `egm-gpu-to-rack` - implements all tests from `egm` suite in the more scalable `gpu-to-rack` fashion
10. `pairwise-tma` - pairwise testing with copies executed by the TMA copy kernel
11. `pairwise-cft` - pairwise testing with CFT reads and writes
12. `multicast-tma` - multicast writes and `multimem.red` reductions executed by the TMA kernels
13. `multicast-cft` - CFT multicast writes and reductions
14. `latency` - latency of memory accesses to device and EGM memory of every other GPU, measured with all GPUs running at the same time
15. `csv` - user-defined pattern read from a CSV file, see [CSV testcase](#csv-testcase). Waived unless `--csvInputFile` is given

Build it with

`cmake . && make -j`

Run the `nvloom_cli` executable with MPI. You want one launch process per GPU. For example: if you are benchmarking 72 GPU GB200 MNNVL domain, you want to launch 4 processes on each of 18 nodes, adding up to 72 total processes.

To run a single suite of tests:

`./nvloom_cli -s SUITE_NAME`

To run a single testcases

`./nvloom_cli -t TESTCASE_NAME`

You can get a list of current testcases with

`./nvloom_cli -l`

Running `nvloom_cli` without arguments will run all testcases available. We recommend against it, instead run appropriate testcases or suites targeting your needs. Nvloom contains a very broad variety of benchmarks, and running every single one might not be an optimal use of time.

For a detailed description of all the CLI options, see [nvloom_cli options](#nvloom_cli-options). For a description of the testcases, see [testcase reference](#testcase-reference).

### Docker container

A sample container definition is provided in the Dockerfile file. To build it, run

`docker buildx build . -t nvloom`

Note that this is only a sample, and you likely want to customize it for your needs.

You can run the built images using container runtimes such as [enroot](https://github.com/NVIDIA/enroot).

You don't need to run nvloom in a container.

# How to benchmark MNNVL domains

For large MNNVL domains, measuring bandwidth between each pair of GPUs can be lengthy. While this project is meant to help with evaluating large MNNVL domains, some testcases are pairwise, executing in O(n^2) time. Such testcases are included to for compatibility with all of `nvbandwidth` testcases, but might not be optimal in run time and could be skipped.

To evaluate a large MNNVL domain, the recommendation is to:

1. Run `gpu-to-rack` suite. For each GPU bandwidth is measured against a constant number of peer GPUs. Those GPUs are selected in a randomized manner. Median is reported. If one GPU has slower connection to the fabric, it will show up on all its benchmarks, but it should have minimal impact on measurement of other GPUs. This is designed to replicate data from typical pairwise benchmarks, but in linear runtime.
2. Run `fabric-stress` suite. This suite focuses on launching many copies simultaneously to saturate the fabric. Each GPU in the MNNVL domain is executing a copy at the same time.
3. Run `rack-to-rack` suite. This suite focuses on benchmarking rack-to-rack communication, pushing as many simultaneous copies as possible.

To run those suites:

```
nvloom_cli -s gpu-to-rack rack-to-rack fabric-stress
```

Both of those suites have variants of SM/CE, write/read, etc.

# How to quickly test a MNNVL fabric

To quickly test MNNVL functionality, running `bisect_device_to_device_write_sm` is recommended. Every single GPU will write to a remote GPU at the same time, running in roughly O(1) time. This test completes in around 3 seconds on a 72-GPU MNNVL domain, including application startup.

```
nvloom_cli -t bisect_device_to_device_write_sm
```

# Terminology

Nvloom_cli contains multiple **suites**

Each suite contains multiple **testcases**

Each testcases executes 1 or more **measurements**

Each measurement can consist of 1 or more simultaneous **copies**

Nvloom(_cli) assumes one process per GPU. Hence, **process** is conflated with **GPU**.

For the remainder of documentation, we define `NUM_GPU` to be the GPU count that nvloom has been launched on. In other worlds, number of processes in `MPI_COMM_WORLD`.

# Load sustainment

When benchmarking simultaneous copies, nvloom will make sure that all copy streams stay loaded until all measured copies finish.

Once the measured copy on a stream ends, nvloom adds one iteration at a time to the stream in a double-buffering fashion to eliminate any gaps in execution.

Load sustainment is only enabled when there are 2 or more simultaneous copies.

Load sustainment is NOT supported for:
- latency measurements
- any multicast reduction operation

When a non-supported operation is combined with a supported operation, load sustainment will trigger for supported operations.

# nvloom_cli options

## --listTestcases

Lists all available testcases that contained in nvloom_cli.

Please note that some testcases might not be available to run based on system configuration. For example, EGM testcases require EGM enabled on the system. However, testcases query availability of features prior to running, and will gracefully waive themselves if requirements are not met.

Controlled with `--listTestcases`/`-l` option.

## --testcase

Controls what testcases are being run during `nvloom_cli` execution. You can obtain list of available testcases with `--listTestcases`/`-l` option.

Controlled with `--testcase`/`-t` option, followed by a list of testcaes.

## --suite

Controls what testcase suites are being run during `nvloom_cli` execution. You can obtain list of available suites with `--help`/`-h` option.

Controlled with `--suite`/`-s` option, followed by a list of suites.

## --allocatorStrategy

Allocator strategy defines how CUDA memory allocations in testcases are handled. There are 3 options available. The default option is `reuse`.

Controlled with `-a` or `--allocatorStrategy` option.

- `unique`: each measurement allocates and frees CUDA memory. This means every single measurement operates on freshly allocated CUDA memory.
- `reuse`: allocations are greedily cached through a C++ wrapper class `AllocationPool`. Allocations in the pool are released at the end of a testcase. This guarantees that each testcase starts with a clean slate, and there's no interference between testcases. However, each testcase will be building the cache from scratch.
- `cudapool`: device and EGM allocations are allocated through CUDA Stream-Ordered Memory Allocator. This strategy utilizes the inherent caching of CUDA memory through the Stream-Ordered Memory Allocator. Multicast allocations are allocated with the `unique` strategy.

Whatever the strategy, the unicast logical endpoints that `cft` memory is bound to are created the first time a testcase needs them and kept until the program exits. Only the memory bound to them follows the strategy.

## --bufferSize

Controls the size of a buffer that the measurements repeatedly copy.

The argument is interpreted as number of bytes. Also accepts k, m, g, t suffixes for kibibytes, mebibytes, gibibytes and tebibytes respectively. Letter case is ignored. Byte count must be divisible by 128 bytes.

The default value is 512 mebibytes

Controlled with `-b` or `--bufferSize` option.

## --richOutput

Controls whether detailed per-measurement data is shown in the output.

When enabled with `-r` or `--richOutput`, individual measurements are shown instead of aggregated statistics. For example, in the `gpu-to-rack` suite, this will show all sample measurements for each rack instead of just the median value. The measurements will be labeled with the specific GPU pairs used.

When disabled (default), only aggregated statistics are shown - for example, just the median value per rack in `gpu-to-rack` suite.

## --gpuToRackSamples

Controls how many samples are taken per rack in the `gpu-to-rack` suite. For each GPU, this many random peer GPUs will be selected from each rack for bandwidth measurements.

The default is 3 samples per rack.

When `--richOutput` is enabled, all sample measurements will be shown. Otherwise, only the median value across the samples is reported.

## --iterations
The `--iterations` option controls how many copy operations are performed within each measurement, not including the initial warmup iteration.

The default is 16.

Controlled with `-i` or `--iterations` option.

## --repeat
The `--repeat` option controls how many times each testcase is executed in a single run. By default, each testcase is run once. You can use this option to repeat the same testcase multiple times.

Controlled with `-c` or `--repeat` option.

For example, `-c 10` will run each selected testcase 10 times in a row.

## --duration

The `--duration` option allows you to specify how long (in seconds) each testcase should be repeated. The testcase will be executed repeatedly until the specified duration has elapsed.

Controlled with `-d` or `--duration` option.

**Note:** You cannot specify both `--duration` and `--repeat` at the same time; only one of these options can be used per run. If neither is specified, each testcase will run once (the default).

## --enableProfiling

The `--enableProfiling` option disables the use of spinkernels during copy operations. It is intended to be used when running under profilers such as Nsight Compute. This may reduce accuracy of performance results due to the lack of spinkernel synchronization.

Spinkernels will not be launched, but spinkernels-related memory allocations and memsets will still occur to minimize the changes in behavior.

# Heatmap plotter

`plot_heatmaps.py` included in the `nvloom_cli` directory produces heatmaps for each testcase of a given `nvloom_cli` output.

To use it, pipe output of `nvloom_cli` into `plot_heatmaps.py` (using an intermediary file is ok).

A heatmap for each testcase will be produced. You can customize the heatmap using following toggles.

## Dependencies

The heatmap plotter is a Python3 application. We recommend running it through `uv` to automatically maintain the dependencies. If `uv` is installed on your system, you can simply run `./plot_heatmaps.py`. If not, you can do `python3 plot_heatmaps.py`, but you will have to manually install the dependencies. The list of dependencies can be found in `plot_heatmaps.py` in a PEP 723 compliant format.

## --path

Controls where the output files will be saved. The default is current directory.

Controlled with `-p` or `--path` option.

## --heatmap_lower_limit

Controls the lower limit of the heatmap color scale. By default, the heatmap plots values from 0 up to the maximum value found in the data. This option allows overriding the lower limit if needed.

This is useful if you want to compare heatmaps from different runs with consistent coloring, or if you want to highlight small differences in the upper range of the dataset.

If the specified value is lower than minimum value in the results, plot_heatmaps.py will trigger an assert.

Controlled with `-l` or `--heatmap_lower_limit` option.

## --heatmap_upper_limit

Controls the upper limit of the heatmap color scale. By default, the heatmap plots values from 0 up to the maximum value found in the data. This option allows overriding the upper limit if needed.

This is useful if you want to compare heatmaps from different runs with consistent coloring, or if you want to highlight small differences in the lower range of the dataset.

If the specified value is higher than maximum value in the results, `plot_heatmaps.py` will trigger an assert.

Controlled with `-u` or `--heatmap_upper_limit` option.

## --title_fontsize, --legend_fontsize, --data_fontsize_scaling_factor

Toggles to adjust font scaling of the graphs. `plot_heatmaps.py` attempts to scale text sizes automatically based on plot dimensions, but this can be challenging when input data dimensions vary significantly (e.g. comparing a 2x2 matrix vs 72x72). These options allow manual adjustment of text sizes if the automatic scaling isn't ideal:

- `--title_fontsize` controls the size of plot titles (default 32)
- `--legend_fontsize` controls the size of axis labels and legends (default 24)
- `--data_fontsize_scaling_factor` applies a multiplier to the automatically calculated font size for the data values shown in cells (default 1.0)

For example, you may want to increase `--data_fontsize_scaling_factor` when plotting small matrices to make the numbers more readable, or decrease it for very large matrices to prevent text overlap.

## --plot_size

Controls the size of the output plots in inches. The default is 32 inches.

This option sets both the width and height of the plot, maintaining a square aspect ratio. Larger values will produce higher resolution plots that are easier to read when zoomed in, but will result in larger file sizes.

Controlled with `--plot_size` option.

## --file_format

Controls the output image file format. The default setting is `png`, but you might want to use other format, e.g. vector files.

Available output formats might vary from system to system, as they depend on installed matplotlib backend. `plot_heatmaps.py` allows you to save your heatmaps in any format supported by the installed matplotlib, however only `png`, `svg` and `pdf` have been tested.

## --no_heatmap_data_labels
Controls whether the heatmap data values are displayed directly on top of each cell in the plot. By default, `plot_heatmaps.py` will render the numeric data value inside each cell of the heatmap for easier visual inspection. However, in certain scenarios, you may want to disable these labels for clarity.

Enable this option to hide data labels from the heatmap plot.

Controlled with `--no_heatmap_data_labels` flag (boolean, default: False).

## --filename_prefix

The `--filename_prefix` option allows you to specify a string that will be prepended to the filenames of all output heatmap images generated by `plot_heatmaps.py`.

## Histogram options

By default, `plot_heatmaps.py` generates heatmap visualizations. You can enable histogram mode instead using the `--histogram` flag. When histogram mode is enabled, the data from each testcase is flattened into a single distribution and displayed as a histogram rather than a 2D heatmap.

### --histogram

Enables histogram mode instead of heatmap mode. When this flag is set, `plot_heatmaps.py` will generate histogram plots showing the distribution of all data values from each testcase.

Controlled with `--histogram` flag (boolean, default: False).

### --histogram_dynamic_min

Controls whether the histogram x-axis range dynamically adjusts to start at the minimum data value. When enabled, the histogram x-axis will start at the minimum value found in the data. When disabled (default), the histogram x-axis will always start at 0, regardless of the minimum value in the data.

Controlled with `--histogram_dynamic_min` flag (boolean, default: False).

### --histogram_bins

Controls the number of bins used in the histogram. More bins provide finer granularity but may make the histogram harder to read if there are too many. Fewer bins provide a smoother, more generalized view of the distribution.

The default is 20 bins.

Controlled with `--histogram_bins` option.

### --seed

The `--seed` option allows you to specify the seed value used to initialize the random number generator, which is used in a multitude of tests. There is no default seed value. If not specified, it is set to a random value.

Controlled with the `--seed` option.

# Testcase reference

Each testcase is defined by a combination memcopy pattern, memcopy parameters, and source/destination memory types.

The name of a testcase, as listed by `--listTestcases` and accepted by `--testcase`, is built from the same parts. Most names follow this scheme:

`[<pattern>_]<source memory>_to_<destination memory>_[<unidir|bidir>_]<read|write>_<copy type>`

For example `gpu_to_rack_egm_to_device_unidir_read_sm`. Memory is `device` or `egm`, copy type is `ce`, `sm`, `tma`, `cft` or `localized_ce`. Multicast testcases and latency testcases (`latency_device`, `latency_egm`) use shorter names.

## Memcopy parameters

### SM/CE

A copy can be executed by either Streaming Multiprocessors (SM) or Copy Engines (CE).

SM copies use a custom memcopy kernel to copy memory. This kernel is implemented as part of nvloom.

CE copies are scheduled with `cuMemcpyAsync`, and CUDA Driver programs the copy engines to copy memory.

### Read/write

A write copy executes memory writes over Nvlink. Source buffer is local to the GPU executing the copy, destination buffer is remote.

A read copy executes memory reads over Nvlink. Source buffer is remote to the GPU executing the copy, destination buffer is local.

### Unidir/bidir

Unidirectional copy is a single copy executed from GPU X to GPU Y.

Bidirectional copy is two simultaneous copies executed from GPU X to GPU Y and from GPU Y to GPU X. Sum of two bandwidths is reported as a result.

## Memory types

### Device (VRAM)

Device memory is multinode-nvlink enabled memory allocated in GPU VRAM memory.

### EGM (Extended GPU Memory)

EGM memory is multinode-nvlink enabled GPU accessible memory allocated in CPU RAM memory.

### Multicast

Multicast memory simultaneously resides in VRAM of all GPUs. Multicast writes to multicast memory are immediately broadcasted to all GPUs.

## Memcopy pattern

### Pairwise

For each pair of GPUs, execute a measurement. This pattern produces a square matrix output, where element (X, Y) is bandwidth result of copy between GPUs X and Y.

For unidirectional benchmarks, this means `NUM_GPU*(NUM_GPU-1)` consecutive measurements.

For bidirectional benchmarks we leverage the inherent symmetry (bidir between X and Y is the same as Y and X), and only `NUM_GPU*(NUM_GPU-1)/2` consecutive measurements are executed.

### GPU-to-rack

In a nutshell: pairwise with sampling. Pairwise testing scales quadratically with `NUM_GPU`, which becomes problematic as multinode Nvlink domains grow.

Instead of testing every pair of GPUs, we test each GPU against a number of sampled GPUs in each rack. A median is reported as the final result (unless `--richOutput` is selected). Those samples are chosen randomly.

An analogy that helps understand GPU-to-rack testing is speedtesting your internet connection. You don't test your bandwidth against every single publicly available server, you only test against a couple of them.

Let's assume one GPU is slower than others, and any copy involving is slower. In GPU-to-rack testing, if one GPU is slower than others, it will show up in two ways:

1. When that GPU is the source/destination of copies (i.e. when we test that specific GPU against samples from other racks), all measurements will be slower and the median for that GPU's row will be lower.

2. When that GPU is randomly selected as a sample peer for testing other GPUs, it will contribute slower measurements. However, since we take the median across multiple samples per rack, a single slow sample has limited impact on the final result - the median will be dominated by the measurements from normal-speed GPUs that were also selected as samples.

This makes GPU-to-rack testing effective at identifying problematic GPUs while being resilient to occasional slow measurements.

### Fully-random

Fully-random runs on all GPUs in the MPI domain. Each GPU executes exactly one copy with a randomly selected peer, which can be any GPU but itself. For write testcases the executing GPU is the source of the copy, for read testcases it is the destination. A GPU can serve as the peer for multiple copies, but never executes more than one copy at a time.

The results of this pattern will vary depending on the GPU pairings. Naturally, some pairings on the MPI domain will be slower than others.

![Example of fully random traffic pattern](docs/fully_random.png)

### Bisect

Bisect runs on all GPUs in the MPI domain. Let's assume we have N GPUs involved.

GPU `X` will write/read to/from GPU `(X+NUM_GPU/2)%NUM_GPU`.

This effectively divides the GPUs into two equal sized groups of GPUs, with bidirectional memcopy executed between consecutive pairs of GPUs from both groups.

![Diagram of bisect traffic pattern](docs/bisect_testing.png)

### Random-permutation

Random-permutation runs on all GPUs in the MPI domain. The GPUs are randomly permuted and results will vary depending on the ordering.

There are two variants of this pattern:

The ring variant pairs the permuted GPUs in a cyclic manner. The `nth` GPU will be the destination of the `(n-1)th` GPU and the source of the `(n+1)th` GPU.

![Example of random permutation ring pattern](docs/random_permutation_ring.png)

The bisect variant applies the bisect pattern to random permutation.

![Example of random permutation bisect pattern](docs/random_permutation_bisect.png)

### Rack-to-rack

Rack-to-rack runs bisect testing between two racks. GPUs in two racks are paired up, and specific traffic pattern is benchmarked between them.

We iterate over all pairs of racks, generating a square matrix of results.

It's essentially "pairwise" testing, but treating the entire rack as a single logical GPU.

### Multi-rack random

Multi-rack random runs on all GPUs in the MPI domain and needs GPUs in at least two racks. It only uses CFT reads and writes. Every GPU copies to a randomly selected GPU in a different rack, all at the same time, so every copy crosses the links between racks. Each GPU is the source of at most one copy and the destination of at most one copy. The pairs are picked so that every GPU takes part, unless one rack holds more than half of all GPUs: then the GPUs of that rack that can't be paired with a GPU in another rack sit out.

Results are reported per pair of racks: element (X, Y) is the total bandwidth of all copies from GPUs in rack X to GPUs in rack Y. The pairs change from run to run, and so do the results.

### All_from_one

All-from-one testcases involve one GPU being memcopy source, and remaining GPUs reading from it.

The "one" GPU doesn't execute any copies, it just handles memory reads from other GPUs.

The remaining GPUs read from the same buffer on the "one" GPU.

This testcase exists only in "read" variant, for similar testcase with "writes" see "all-to-one"

### All_to_one

All-to-one testcases involve one GPU being memcopy destination, and remaining GPUs writing to it.

The "one" GPU doesn't execute any copies, it just handles memory writes from other GPUs.

The remaining GPUs write to exclusive per-GPU memory buffers on the "one" GPU. This is different compared to "all-from-one" - multiple GPUs writing to the same buffer is not well defined. We need each writing GPU to have a separate target buffer on the "one" GPU.

This testcase exists only in "write" variant, for similar testcase with "reads" see "all-from-one"

### Multicast_one_to_all

Each measurement in `multicast_one_to_all_mc` copies data from a regular "device" buffer on the source GPU to a multicast allocation that's allocated on all GPUs in the job. Writing to a multicast buffer will implicitly broadcast the data to all other devices.

This is done with a custom kernel, as writes to multicast memory have to be with multicast instructions.

Bandwidth of the "continuous arrow" copy is reported, however it causes `NUM_GPU-1` times more bandwidth to occur on the Nvlink fabric.

![Diagram of multicast traffic pattern](docs/multicast.png)

### Multicast_all_to_all

`multicast_all_to_all_mc` measures bandwidth of every single GPU broadcasting to every single GPU at the same time. In essence, it's `NUM_GPU` of `multicast_one_to_all_mc` running simultaneously.

Sum of all "continuous arrow" bandwidth is reported.

### Multicast_one_to_all_mc_red: multimem.red

Each measurement in `multicast_one_to_all_mc_red` performs an addition of data from a regular "device" buffer on the source GPU to a multicast allocation that's allocated on all GPUs in the job. Multimem.red PTX instruction is used for this reduction. For more information, see [Data Movement and Conversion Instructions: multimem.ld_reduce, multimem.st, multimem.red](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-multimem)

![Diagram of multicast multimem.red traffic pattern](docs/multicast_red.png)

### Multicast_all_to_all_mc_red: multimem.red

`multicast_all_to_all_mc_red` measures bandwidth of every single GPU adding data (reducing) to every single GPU at the same time. In essence, it's `NUM_GPU` of `multicast_one_to_all_mc_red` running simultaneously.

### Multicast_all_to_one_mc_ld_reduce: multimem.ld_reduce

Each measurement in `multicast_all_to_one_mc_ld_reduce` performs a sum of data residing on all GPUs and saves the result to local memory. Multimem.ld_reduce PTX instruction is used for this reduction. For more information, see [Data Movement and Conversion Instructions: multimem.ld_reduce, multimem.st, multimem.red](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-multimem)

![Diagram of multicast multimem.ld_reduce traffic pattern](docs/multicast_ld_reduce.png)

### Multicast_all_to_all_mc_ld_reduce: multimem.ld_reduce

`multicast_all_to_all_mc_ld_reduce` measures bandwidth of every single GPU reducing data from every single GPU at the same time. In essence, it's `NUM_GPU` of `multicast_all_to_one_mc_ld_reduce` running simultaneously.

### Latency

Latency testcases measure how long a single memory read over Nvlink takes. The executing GPU chases pointers through a buffer on another GPU: every hop reads the offset of the next one, so the reads execute one at a time. The average time of a hop is reported, in nanoseconds.

Every pair of GPUs is measured. In the output, rows are the executing GPUs and columns the GPUs whose memory is read. All GPUs measure at the same time, each against a different peer.

`latency_device` and `latency_egm` read with regular loads. `latency_device_cft` reads with the CUDA Compute Fabric Transport programming model: every hop is a CFT read of 16 bytes into shared memory, which the SM waits for.

# CSV testcase

CSV testcase allows the user to run an arbitrary communication pattern benchmark, defined by a text file, and not requiring any code changes nor recompilation.

## Input file
Controlled with `--csvInputFile` parameter.

The input file is a plain CSV file with columns deliminated by commas. Outside of the "comment" parameter, any whitespace is discarded, and everything is converted to lower case before parsing.

This file must be available to all processes.

## Output file
Controlled with `--csvOutputFile` parameter.

Output of the testcase will be saved to a given file by MPI rank 0.

Input and output file parameter can point to the same file. In this case, the input file will be overriden with the output.

The generated output file can be used as an input file for another benchmark run.

## Concurrent benchmarks

Be careful when scheduling multiple benchmarks to be executed by the same GPU. Don't schedule two benchmarks using SMs on the same GPU at the same time. For example, you can't concurrently do:

- SM copy and latency benchmark
- SM copy and multicast operation
- multicast operation and latency benchmark

Doing a CE copy and SM operation at the same time is permissible.

## CSV format

First line is the header, and is ignored by the CSV parser.

### Example

```csv
measurement_id, bandwidth/latency, gpu_src_id, gpu_dst_id, iteration_count, mem_src_type, mem_dst_type, write/read, ce/sm/multicast, buffer_size, comment, result [GB/s] [ns]
0, bandwidth, 0, 1, default, device, egm, write, ce, default, bidir_egm
0, bandwidth, 1, 0, default, egm, device, read, ce, default, bidir_egm
1, bandwidth, 0, 1, default, device, device, write, ce, 10000K, unidir_egm
2, bandwidth, 1, 1, 32, device, device, write, ce, 256M, all_to_one
2, bandwidth, 2, 1, 32, device, device, write, ce, 256M, all_to_one
2, bandwidth, 3, 1, 32, device, device, write, ce, 256M, all_to_one
3, latency, 3, 1, default, device, ignored, ignored, ignored, ignored, latency
4, bandwidth, 3, 1, default, device, device, write, ce, 1G, latency_under_load
4, latency, 1, 3, 40000, device, ignored, ignored, ignored, ignored, latency_under_load
5, bandwidth, 0, 0, default, device, multicast, write, mc, default, multicast_one_to_all
```

An example exercising the CFT and localized operation types, which require a newer CUDA toolkit:

```csv
measurement_id, bandwidth/latency, gpu_src_id, gpu_dst_id, iteration_count, mem_src_type, mem_dst_type, write/read, ce/sm/multicast, buffer_size, comment, result [GB/s] [ns]
0, bandwidth, 0, 1, default, device, device, read, cft, 10000K, cft_read
1, bandwidth, 0, 1, default, device, device, write, cft, 10000K, cft_write
2, bandwidth, 0, 1, default, device, device, read, localized_ce, 1G, localized
3, bandwidth, 0, 0, default, device, multicast, write, cft_mc, default, cft_multicast_one_to_all
4, latency, 1, 0, default, cft, ignored, ignored, ignored, ignored, cft_latency
```

### Measurement ID

Each line starts with `measurement_id`. If multiple lines have the same `measurement_id`, those benchmarks will be executed simultaneously. This enables you to write traffic patterns such as bidirectional or all-to-one.

`measurement_id` should start at 0. Beyond repetitions, `measurement_id`s should be consecutive.

Allocation pools (-a/--allocatorStrategy=reuse) will be cleared between each measurement.

### Bandwidth/latency

Each line describes either a "bandwidth" or "latency" operation. Second column should contain either `bandwidth` or `latency`.

Bandwidth line is of format:

measurement_id, BANDWIDTH, gpu_src_id, gpu_dst_id, iteration_count, mem_src_type, mem_dst_type, write/read, ce/sm/multicast, buffer_size, comment

Latency line is of format:

measurement_id, LATENCY, gpu_src_id, exec_gpu_id, iteration_count, mem_src_type, ignored, ignored, ignored, ignored, comment

### Source GPU

MPI rank of the process/GPU where source memory is allocated.

### Destination GPU/executing GPU

For bandwidth, MPI rank of the process/GPU where destination memory is allocated.

For latency, MPI rank of the GPU accessing the source memory.

### Iteration count

How many iterations of bandwidth/latency benchmarks to execute. You can specify `default` to get the default iteration count used by nvloom_cli. Otherwise it must be an integer between 1 and 2147483647.

### Source memory type

Type of memory for the source buffer. Can be either `device`, `egm`, `multicast`, `cft`, `cft_multicast` or `localized`.

Latency tests operate on the source memory buffer, however, only `device`, `egm` and `cft` are accepted. With `cft`, the memory is read with CFT reads, as in `latency_device_cft`. Source and executing GPU have to be different.

### Destination memory type

Type of memory for the destination buffer. Can be either `device`, `egm`, `multicast`, `cft`, `cft_multicast` or `localized`.

For latency tests, this parameter is ignored.

### Memory types required by an operation type

`cft`, `cft_multicast` and `localized` memory is only usable by the operation types that require it, and nvloom substitutes it automatically, so in practice you don't have to spell those types out:

- for `cft` copies, `device` memory is replaced with `cft` memory
- for `cft_mc` copies, `multicast` destination memory is replaced with `cft_multicast` memory
- for `localized_ce` copies, `device` memory is replaced with `localized` memory

Spelling those memory types out explicitly is allowed, but only makes sense when it matches the operation type.

### Copy direction: write/read

Whether the test is executed as a "read" (destination GPU executing the copy) or "write" (source GPU executing the copy).

For latency tests, this parameter is ignored.

### Operation type: ce/sm/mc

How the copy is executed.

For `ce`, the copy is scheduled through `cuMemcpyAsync`.

For `sm`, the copy is executed by a custom memcpy kernel.

For `mc` the copy is executed by a custom multicast memcpy kernel. In `mc` case, the source memory has to be either `device` or `egm`, and the destination memory has to be `multicast`. Moreover, the copy direction has to be `write`. Nvloom allocates multicast memory on every single process/GPU, so multicast copies will be writing to every single GPU visible to nvloom.

For `localized_ce`, the copy is scheduled through `cuMemcpyAsync`, but both buffers are allocated as localized memory: the buffer is split between the locality domains of a GPU, and the copy is split into a per-locality-domain copy.

For `cft`, the copy is executed with the CUDA Compute Fabric Transport programming model. Direction selects the CFT flavor - `read` benchmarks a CFT read, `write` benchmarks a CFT write. Source and destination GPU have to be different.

For `cft_mc`, a CFT multicast write is benchmarked. As with `mc`, the destination memory has to be `multicast` and the direction has to be `write`.

Multicast reductions (`mc_ld_reduce`, `mc_red_single`, `mc_red_all`, `tma_mc_red_single`, `tma_mc_red_all`, `cft_mc_red_single`, `cft_mc_red_all`, `cft_mc_pullred`) are not supported in the CSV testcase.

For latency tests, this parameter is ignored.

### Buffer size

Size of the buffer to copy, in bytes.

You can also use `k`, `m`, `g` and `t` suffixes, meaning `1024`, `1024*1024`, `1024*1024*1024` and `1024*1024*1024*1024`. For example, `10k` will be evaluated to 10240 bytes.

For `ce` and `localized_ce` copies, the byte count must be divisible by 16. For every other operation type it must be divisible by 128, as with `--bufferSize`.

For latency tests, this parameter is ignored.

### Comment

A string that will be printed out verbatim when outputting results.

## Result

Results are printed out as last column.

For bandwidth testcases, the results are reported in GB/s.

For latency testcases, the results are reported in nanoseconds.
