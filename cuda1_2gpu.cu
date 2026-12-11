// CUDA Version 1, optional two-GPU experiment for CS4442.
// LLM-generated initial multi-GPU adaptation; student must test, analyze, and attribute.
// Uses Mike's shared binary format and independent serial CPU reference.
// Compare modes with identical code, dataset, compile flags, and GPU setup:
// nvcc -std=c++17 -O3 --fmad=false -I. cuda1_2gpu.cu kmeans/serial.cpp -o cuda1_2gpu
// ./cuda1_2gpu kmeans/datasets/small.bin 10 256 1
// ./cuda1_2gpu kmeans/datasets/small.bin 10 256 2

#include <cuda_runtime.h>
#include "kmeans/dataset.hpp"
#include "kmeans/serial.hpp"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  std::cerr << "CUDA failure " << cudaGetErrorString(e) << " at " << __FILE__ \
            << ':' << __LINE__ << '\n'; std::exit(1); } } while (0)

__global__ void mg_assign(const float* points, const float* centers,
                          int* labels, int n, int D, int K) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float best = INFINITY;
  int cluster = 0;
  for (int k = 0; k < K; ++k) {
    float dist = 0.0f;
    for (int d = 0; d < D; ++d) {
      float diff = points[static_cast<size_t>(d)*n + i] - centers[k*D + d];
      dist += diff*diff;
    }
    if (dist < best) { best=dist; cluster=k; }
  }
  labels[i]=cluster;
}

__global__ void mg_accumulate(const float* points, const int* labels,
                              double* sums, unsigned long long* counts,
                              int n, int D) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  int k=labels[i];
  atomicAdd(&counts[k], 1ULL);
  for (int d=0; d<D; ++d)
    atomicAdd(&sums[k*D+d], static_cast<double>(points[static_cast<size_t>(d)*n+i]));
}

struct DevicePart {
  int id=0, n=0, offset=0;
  cudaStream_t stream=nullptr;
  float *points=nullptr, *centers=nullptr;
  int* labels=nullptr;
  double* sums=nullptr;
  unsigned long long* counts=nullptr;
  double* host_sums=nullptr;                  // pinned host buffer
  unsigned long long* host_counts=nullptr;    // pinned host buffer
  std::vector<float> soa;                    // prepared before timing
};

using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double,std::milli>(b-a).count();
}

int main(int argc, char** argv) {
  if (argc != 5 && argc != 6) {
    std::cerr << "Usage: ./cuda1_2gpu <dataset.bin> <iterations> <threads/block> <num_gpus:1|2> [--skip-verify]\n";
    return 1;
  }
  try {
    const std::string filename=argv[1];
    int iters=std::stoi(argv[2]), threads=std::stoi(argv[3]), gpu_count=std::stoi(argv[4]);
    // The optional flag is specifically --skip-verify; fail on anything else.
    if (argc==6 && std::string(argv[5])!="--skip-verify")
      throw std::runtime_error("Unknown argument (expected --skip-verify)");
    bool do_verify=(argc==5);
    if (iters<1 || threads<32 || threads>1024 || threads%32 || (gpu_count!=1 && gpu_count!=2))
      throw std::runtime_error("Invalid iterations, threads, or number of GPUs");
    Dataset data=load_dataset(filename);
    const size_t N=data.points.size()/data.D;
    const int D=data.D, K=data.K;
    if (N>static_cast<size_t>(INT_MAX)) throw std::runtime_error("Dataset too large for int indexing");
    if (gpu_count==2 && N<2) throw std::runtime_error("Need at least two points");
    int available=0; CUDA_CHECK(cudaGetDeviceCount(&available));
    if (available<gpu_count) throw std::runtime_error("Not enough CUDA GPUs on this node");
    const size_t center_elements=static_cast<size_t>(K)*D;
    const size_t centers_bytes=center_elements*sizeof(float);
    const size_t sums_bytes=center_elements*sizeof(double);
    const size_t counts_bytes=static_cast<size_t>(K)*sizeof(unsigned long long);
    std::vector<float> initial_centers(data.points.begin(),data.points.begin()+center_elements);
    std::vector<float> reference_centers=initial_centers;
    std::vector<int> reference_labels;
    if(do_verify) {
      reference_labels.assign(N,-1);
      std::vector<IterationStats> ref_stats(iters);
      run_kmeans(data.points,reference_centers,reference_labels,N,D,K,ref_stats);
    }

    std::vector<DevicePart> parts(gpu_count);
    // The selected devices are explicit: 0 for the baseline, 0 and 1 for the 2-GPU run.
    for(int g=0;g<gpu_count;++g) {
      DevicePart& p=parts[g]; p.id=g;
      p.offset=static_cast<int>((N*g)/gpu_count);
      p.n=static_cast<int>((N*(g+1))/gpu_count)-p.offset;
      p.soa.resize(static_cast<size_t>(p.n)*D);
      for(int d=0;d<D;++d)
        for(int j=0;j<p.n;++j)
          p.soa[static_cast<size_t>(d)*p.n+j]=data.points[(static_cast<size_t>(p.offset)+j)*D+d];
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream,cudaStreamNonBlocking));
      CUDA_CHECK(cudaMalloc(&p.points,p.soa.size()*sizeof(float)));
      CUDA_CHECK(cudaMalloc(&p.centers,centers_bytes));
      CUDA_CHECK(cudaMalloc(&p.labels,static_cast<size_t>(p.n)*sizeof(int)));
      CUDA_CHECK(cudaMalloc(&p.sums,sums_bytes));
      CUDA_CHECK(cudaMalloc(&p.counts,counts_bytes));
      CUDA_CHECK(cudaMallocHost(&p.host_sums,sums_bytes));
      CUDA_CHECK(cudaMallocHost(&p.host_counts,counts_bytes));
    }
    // Pinned centroids ensure asynchronous H2D broadcasts can be queued for both GPUs.
    float* host_centers=nullptr;
    CUDA_CHECK(cudaMallocHost(&host_centers,centers_bytes));
    std::copy(initial_centers.begin(),initial_centers.end(),host_centers);
    std::vector<double> merged_sums(center_elements);
    std::vector<unsigned long long> merged_counts(K);
    std::vector<int> final_labels(N,-1);
    auto time_start=Clock::now();
    // Static points are copied once; all other data is exchanged every iteration.
    for(DevicePart& p:parts) {
      CUDA_CHECK(cudaSetDevice(p.id));
      CUDA_CHECK(cudaMemcpy(p.points,p.soa.data(),p.soa.size()*sizeof(float),cudaMemcpyHostToDevice));
    }
    auto after_input=Clock::now();
    double merge_ms=0;
    for(int iteration=0;iteration<iters;++iteration) {
      // Queue BOTH devices' full kernels and D2H partial reductions BEFORE synchronizing.
      for(DevicePart& p:parts) {
        CUDA_CHECK(cudaSetDevice(p.id));
        CUDA_CHECK(cudaMemcpyAsync(p.centers,host_centers,centers_bytes,cudaMemcpyHostToDevice,p.stream));
        CUDA_CHECK(cudaMemsetAsync(p.sums,0,sums_bytes,p.stream));
        CUDA_CHECK(cudaMemsetAsync(p.counts,0,counts_bytes,p.stream));
        int blocks=(p.n+threads-1)/threads;
        mg_assign<<<blocks,threads,0,p.stream>>>(p.points,p.centers,p.labels,p.n,D,K);
        CUDA_CHECK(cudaGetLastError());
        mg_accumulate<<<blocks,threads,0,p.stream>>>(p.points,p.labels,p.sums,p.counts,p.n,D);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(p.host_sums,p.sums,sums_bytes,cudaMemcpyDeviceToHost,p.stream));
        CUDA_CHECK(cudaMemcpyAsync(p.host_counts,p.counts,counts_bytes,cudaMemcpyDeviceToHost,p.stream));
      }
      for(DevicePart& p:parts) {
        CUDA_CHECK(cudaSetDevice(p.id));
        CUDA_CHECK(cudaStreamSynchronize(p.stream));
      }
      auto merge_start=Clock::now();
      std::fill(merged_sums.begin(),merged_sums.end(),0.0);
      std::fill(merged_counts.begin(),merged_counts.end(),0ULL);
      for(const DevicePart& p:parts) {
        for(int k=0;k<K;++k) merged_counts[k]+=p.host_counts[k];
        for(size_t i=0;i<center_elements;++i) merged_sums[i]+=p.host_sums[i];
      }
      // Same reciprocal-style centroid update as the shared serial reference.
      // Empty clusters keep their previous centroid.
      for(int k=0;k<K;++k) {
        if(merged_counts[k]) {
          double inverse=1.0/static_cast<double>(merged_counts[k]);
          for(int d=0;d<D;++d) {
            size_t index=static_cast<size_t>(k)*D+d;
            host_centers[index]=static_cast<float>(merged_sums[index]*inverse);
          }
        }
      }
      merge_ms+=ms(merge_start,Clock::now());
    }
    auto after_iterations=Clock::now();
    // Retrieve the LAST assignment, which mirrors the serial reference's labels.
    for(DevicePart& p:parts) {
      CUDA_CHECK(cudaSetDevice(p.id));
      CUDA_CHECK(cudaMemcpy(final_labels.data()+p.offset,p.labels,
                            static_cast<size_t>(p.n)*sizeof(int),cudaMemcpyDeviceToHost));
    }
    auto time_stop=Clock::now();

    int label_errors=0,center_errors=0;
    double max_abs_err=0;
    if(do_verify) {
      for(size_t i=0;i<N;++i) label_errors+=(final_labels[i]!=reference_labels[i]);
      for(size_t i=0;i<center_elements;++i) {
        double err=std::abs(static_cast<double>(host_centers[i])-reference_centers[i]);
        max_abs_err=std::max(max_abs_err,err);
        if(!std::isfinite(host_centers[i]) || !(err < 1e-5+1e-5*std::abs(reference_centers[i])))
          ++center_errors;
      }
    }
    std::cout<<std::fixed<<std::setprecision(6)
             <<"CUDA1 multi-GPU experiment: "<<filename<<"\n"
             <<"N="<<N<<" D="<<D<<" K="<<K<<" iterations="<<iters
             <<" threads/block="<<threads<<" GPUs="<<gpu_count<<" seed="<<data.seed<<"\n"
             <<"Static input H2D: "<<ms(time_start,after_input)<<" ms\n"
             <<"Iteration wall time: "<<ms(after_input,after_iterations)<<" ms\n"
             <<"  of which CPU centroid merge/update: "<<merge_ms<<" ms\n"
             <<"Final labels D2H: "<<ms(after_iterations,time_stop)<<" ms\n"
             <<"End-to-end timed work: "<<ms(time_start,time_stop)<<" ms\n";
    if(do_verify)
      std::cout<<"Label mismatches: "<<label_errors<<"\n"
               <<"Centroid mismatches: "<<center_errors<<"\n"
               <<"Max centroid absolute error: "<<max_abs_err<<"\n"
               <<((label_errors==0&&center_errors==0)?"PASS":"FAIL")<<"\n";
    else std::cout<<"Verification: SKIPPED (benchmark only)\n";

    for(DevicePart& p:parts) {
      CUDA_CHECK(cudaSetDevice(p.id));
      CUDA_CHECK(cudaFree(p.points)); CUDA_CHECK(cudaFree(p.centers));
      CUDA_CHECK(cudaFree(p.labels)); CUDA_CHECK(cudaFree(p.sums)); CUDA_CHECK(cudaFree(p.counts));
      CUDA_CHECK(cudaFreeHost(p.host_sums)); CUDA_CHECK(cudaFreeHost(p.host_counts));
      CUDA_CHECK(cudaStreamDestroy(p.stream));
    }
    CUDA_CHECK(cudaFreeHost(host_centers));
    return do_verify && (label_errors||center_errors) ? 2 : 0;
  } catch (const std::exception& ex) {
    std::cerr<<"Error: "<<ex.what()<<'\n'; return 1;
  }
}

