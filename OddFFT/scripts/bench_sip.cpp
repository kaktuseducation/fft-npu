// scripts/bench_sip.cpp  (FFTBench)
//
// A second vendor baseline, alongside scripts/bench_mindspore.py: the FFT
// from Huawei's own AscendSiPBoost ("SiP") library, on the same input_x.bin,
// on the same Ascend device.  Where bench_mindspore.py measures a general
// ML-framework op (mindspore.ops.fft, with MindSpore's graph/dispatch layer
// sitting on top of the actual transform), this measures a native ACL call
// straight into the signal-processing library -- no framework in between.
//
// This exists because the MindSpore numbers at small N are dominated by
// framework dispatch overhead (~300-450 us, see FFTBench/logs and INSIGHTS.md)
// rather than by compute, which makes MindSpore alone a misleading stand-in
// for "what the vendor's hardware can do". SiP is the fair comparison: same
// device, a vendor-tuned kernel, no ML-framework tax.
//
// Output is deliberately in the SAME format bench_mindspore.py writes, so it
// drops into the existing analysis (cross_impl.py, make_comparison.py) with
// impl="sip" alongside impl="mindspore":
//   --csv       variant,N,tile_size,npu_avg_us,cpu_avg_us,total_avg_us,total_min_us,total_max_us
//   --split     impl,N,run,h2d_us,compute_us,d2h_us,total_us
//   --validation impl,variant,N,tile_size,status,mismatches,points,err_ratio,max_abs_err,max_rel_err
//
// Build (on the lab machine, with CANN + SiP installed and sourced):
//   source /usr/local/Ascend/ascend-toolkit/set_env.sh
//   source <sip_install_path>/asdsip/set_env.sh     # or SiP's own set_env.sh
//   g++ -std=c++17 -O2 bench_sip.cpp -o bench_sip \
//       -I${ASCEND_HOME_PATH}/include -I${ASD_SIP_HOME}/include \
//       -L${ASCEND_HOME_PATH}/lib64 -L${ASD_SIP_HOME}/lib \
//       -lascendcl -lasdsip -Wl,-rpath,${ASCEND_HOME_PATH}/lib64,-rpath,${ASD_SIP_HOME}/lib
//
// Run (same CLI shape as bench_mindspore.py, same defaults):
//   ./bench_sip --input ./input/input_x.bin --golden ./output/golden.bin \
//               --warmup 5 --runs 20 --device-id 0 \
//               --csv ./output/sip_baseline.csv \
//               --split ./output/sip_split_all_runs.csv \
//               --validation ./output/validation.csv
//
// The exact header/library paths and the install path of SiP are
// environment-specific -- see the SiP README for `bash build.sh` and
// `source output/set_env.sh`, or wherever your install_path puts
// asdsip/set_env.sh after `--install --install-path=...`.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "asdsip.h"

using namespace AsdSip;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = (x);                                                               \
        if (__ret != ::ACL_SUCCESS) {                                                         \
            fprintf(stderr, "[ERROR] %s:%d  aclError=%d  (%s)\n",                           \
                    __FILE__, __LINE__, (int)__ret, #x);                                    \
            exit(1);                                                                        \
        }                                                                                   \
    } while (0)

#define CHECK_ASD(x)                                                                        \
    do {                                                                                    \
        AsdSip::AspbStatus __ret = (x);                                                     \
        if (__ret != AsdSip::ErrorType::ACL_SUCCESS) {                                      \
            fprintf(stderr, "[ERROR] %s:%d  asdFft call failed  (%s)\n",                    \
                    __FILE__, __LINE__, #x);                                                \
            exit(1);                                                                        \
        }                                                                                   \
    } while (0)

namespace {

struct Args {
    std::string input      = "./input/input_x.bin";
    std::string golden     = "./output/golden.bin";
    int warmup             = 5;
    int runs               = 20;
    int device_id          = 0;
    std::string csv        = "./output/sip_baseline.csv";
    std::string split      = "./output/sip_split_all_runs.csv";
    std::string validation = "./output/validation.csv";
    bool no_csv            = false;
};

Args parse_args(int argc, char **argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "[ERROR] missing value for %s\n", s.c_str()); exit(1); }
            return argv[++i];
        };
        if (s == "--input") a.input = next();
        else if (s == "--golden") a.golden = next();
        else if (s == "-w" || s == "--warmup") a.warmup = std::stoi(next());
        else if (s == "-b" || s == "--runs") a.runs = std::stoi(next());
        else if (s == "-d" || s == "--device-id") a.device_id = std::stoi(next());
        else if (s == "--csv") a.csv = next();
        else if (s == "--split") a.split = next();
        else if (s == "--validation") a.validation = next();
        else if (s == "--no-csv") a.no_csv = true;
        else { fprintf(stderr, "[ERROR] unknown argument: %s\n", s.c_str()); exit(1); }
    }
    return a;
}

std::vector<float> read_bin_f32(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[ERROR] %s not found - run scripts/gen_data.py first\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<float> out(bytes / sizeof(float));
    size_t got = fread(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    if (got != out.size()) { fprintf(stderr, "[ERROR] short read on %s\n", path.c_str()); exit(1); }
    return out;
}

bool file_exists(const std::string &p) {
    FILE *f = fopen(p.c_str(), "r");
    if (f) { fclose(f); return true; }
    return false;
}

double mean(const std::vector<double> &v) {
    double s = 0.0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / v.size();
}
double vmin(const std::vector<double> &v) { return *std::min_element(v.begin(), v.end()); }
double vmax(const std::vector<double> &v) { return *std::max_element(v.begin(), v.end()); }

} // namespace

int main(int argc, char **argv) {
    Args a = parse_args(argc, argv);

    // ---- load input, same interleaved r/i layout as every other bench here
    std::vector<float> raw = read_bin_f32(a.input);
    int64_t N = (int64_t)raw.size() / 2;
    std::vector<float> xr(N), xi(N);
    for (int64_t i = 0; i < N; ++i) { xr[i] = raw[2*i]; xi[i] = raw[2*i+1]; }

    // ---- ACL + device setup
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(a.device_id));
    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream));

    // ---- device buffers: complex64 in, complex64 out, ND, shape (1, N)
    //      (batchSize=1, horizontal FFT -- matches the single-vector case
    //      bench_mindspore.py and bench_numpy.py both measure)
    void *inDev = nullptr, *outDev = nullptr;
    const size_t complexBytes = (size_t)N * 2 * sizeof(float); // interleaved re/im, complex64
    CHECK_ACL(aclrtMalloc(&inDev,  complexBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&outDev, complexBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    // Host-side interleaved complex64 buffer built from xr/xi, matching the
    // [r0,i0,r1,i1,...] layout read from input_x.bin.
    std::vector<float> hostInterleaved(N * 2);
    for (int64_t i = 0; i < N; ++i) { hostInterleaved[2*i] = xr[i]; hostInterleaved[2*i+1] = xi[i]; }
    std::vector<float> hostOut(N * 2, 0.0f);

    int64_t shape[2]  = {1, N};     // (batchSize, fftSize)
    int64_t stride[2] = {N, 1};
    aclTensor *inTensor  = aclCreateTensor(shape, 2, aclDataType::ACL_COMPLEX64, stride, 0,
                                           aclFormat::ACL_FORMAT_ND, shape, 2, inDev);
    aclTensor *outTensor = aclCreateTensor(shape, 2, aclDataType::ACL_COMPLEX64, stride, 0,
                                           aclFormat::ACL_FORMAT_ND, shape, 2, outDev);

    // ---- FFT handle + plan
    asdFftHandle handle;
    CHECK_ASD(asdFftCreate(handle));
    CHECK_ASD(asdFftMakePlan1D(handle, N, asdFftType::ASCEND_FFT_C2C,
                               asdFftDirection::ASCEND_FFT_FORWARD, /*batchSize=*/1));
    size_t workSize = 0;
    CHECK_ASD(asdFftGetWorkspaceSize(handle, workSize));
    void *workspace = nullptr;
    if (workSize > 0) CHECK_ACL(aclrtMalloc(&workspace, workSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ASD(asdFftSetWorkspace(handle, workspace));
    CHECK_ASD(asdFftSetStream(handle, stream));

    printf("================================================================\n");
    printf("[BENCH ] impl=sip/fft  N=%ld  tile=0  warmup=%d  runs=%d\n", (long)N, a.warmup, a.runs);
    printf("[BENCH ] op=asdFftExecC2C  device=Ascend:%d  dtype=complex64\n", a.device_id);
    printf("[BENCH ] barrier=aclrtSynchronizeStream\n");
    printf("[BENCH ] twiddles=internal (SiP) - vendor baseline (native, no ML framework)\n");
    printf("----------------------------------------------------------------\n");

    // ---- warmup: pays for plan/tiling lookup and any first-call cost,
    //      exactly as bench_mindspore.py's warmup excludes graph compilation.
    for (int w = 0; w < std::max(a.warmup, 1); ++w) {
        CHECK_ACL(aclrtMemcpy(inDev, complexBytes, hostInterleaved.data(), complexBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ASD(asdFftExecC2C(handle, inTensor, outTensor));
        CHECK_ACL(aclrtSynchronizeStream(stream));
    }
    printf("[WARMUP] %d/%d done\n", std::max(a.warmup, 1), std::max(a.warmup, 1));

    std::vector<double> h2d_us, compute_us, d2h_us, total_us;
    for (int i = 0; i < a.runs; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        CHECK_ACL(aclrtMemcpy(inDev, complexBytes, hostInterleaved.data(), complexBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        auto t1 = std::chrono::high_resolution_clock::now();

        CHECK_ASD(asdFftExecC2C(handle, inTensor, outTensor));
        CHECK_ACL(aclrtSynchronizeStream(stream));   // same role as MindSpore's sync() barrier
        auto t2 = std::chrono::high_resolution_clock::now();

        CHECK_ACL(aclrtMemcpy(hostOut.data(), complexBytes, outDev, complexBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        auto t3 = std::chrono::high_resolution_clock::now();

        double h2d  = std::chrono::duration<double, std::micro>(t1 - t0).count();
        double comp = std::chrono::duration<double, std::micro>(t2 - t1).count();
        double d2h  = std::chrono::duration<double, std::micro>(t3 - t2).count();
        double tot  = std::chrono::duration<double, std::micro>(t3 - t0).count();

        h2d_us.push_back(h2d); compute_us.push_back(comp); d2h_us.push_back(d2h); total_us.push_back(tot);

        printf("[RUN   ] %d/%d  npu_us=%10.2f  cpu_us=%10.2f  total_us=%10.2f\n",
               i + 1, a.runs, comp, h2d + d2h, tot);

        if (!a.no_csv && !a.split.empty()) {
            bool need_header = !file_exists(a.split);
            FILE *f = fopen(a.split.c_str(), "a");
            if (f) {
                if (need_header) fputs("impl,N,run,h2d_us,compute_us,d2h_us,total_us\n", f);
                fprintf(f, "sip,%ld,%d,%.2f,%.2f,%.2f,%.2f\n", (long)N, i + 1, h2d, comp, d2h, tot);
                fclose(f);
            }
        }
    }

    double npu_avg = mean(compute_us);
    double cpu_avg = mean(h2d_us) + mean(d2h_us);
    double tot_avg = mean(total_us), tot_min = vmin(total_us), tot_max = vmax(total_us);

    printf("----------------------------------------------------------------\n");
    printf("H2D:   avg=%.2f us\n", mean(h2d_us));
    printf("NPU:   avg=%.2f us  min=%.2f us  max=%.2f us\n", npu_avg, vmin(compute_us), vmax(compute_us));
    printf("D2H:   avg=%.2f us\n", mean(d2h_us));
    printf("CPU:   avg=%.2f us  (h2d+d2h)\n", cpu_avg);
    printf("Total: avg=%.2f us  min=%.2f us  max=%.2f us\n", tot_avg, tot_min, tot_max);
    printf("[RESULT] impl=sip/fft N=%ld tile=0 npu_us=%.2f cpu_us=%.2f total_us=%.2f min_us=%.2f max_us=%.2f stages_npu=0 stages_cpu=0\n",
           (long)N, npu_avg, cpu_avg, tot_avg, tot_min, tot_max);

    // ---- correctness check against the same golden.bin every other impl uses
    if (file_exists(a.golden)) {
        std::vector<float> g = read_bin_f32(a.golden);
        int64_t points = (int64_t)g.size() / 2;
        int64_t bad = 0;
        double max_abs = 0.0, max_rel = 0.0;
        for (int64_t i = 0; i < std::min(points, N); ++i) {
            double or_ = hostOut[2*i],   oi_ = hostOut[2*i+1];
            double gr  = g[2*i],         gi  = g[2*i+1];
            double adr = std::fabs(or_ - gr), adi = std::fabs(oi_ - gi);
            double abs_err = std::sqrt(adr*adr + adi*adi);
            double gmag = std::sqrt(gr*gr + gi*gi);
            double rel_err = abs_err / std::max(gmag, 1e-30);
            bool close = (adr <= 1e-3 + 1e-3*std::fabs(gr)) && (adi <= 1e-3 + 1e-3*std::fabs(gi));
            if (!close) ++bad;
            max_abs = std::max(max_abs, abs_err);
            max_rel = std::max(max_rel, rel_err);
        }
        double ratio = points > 0 ? (double)bad / (double)points : 0.0;
        const char *status = (ratio <= 1e-3) ? "PASS" : "FAIL";
        printf("[VERIFY] impl=sip/fft N=%ld tile=0 status=%s mismatches=%ld/%ld err_ratio=%.6f tol=1.0e-03 max_abs=%.3e max_rel=%.3e\n",
               (long)N, status, (long)bad, (long)points, ratio, max_abs, max_rel);

        if (!a.no_csv && !a.validation.empty()) {
            bool need_header = !file_exists(a.validation);
            FILE *f = fopen(a.validation.c_str(), "a");
            if (f) {
                if (need_header)
                    fputs("impl,variant,N,tile_size,status,mismatches,points,err_ratio,max_abs_err,max_rel_err\n", f);
                fprintf(f, "sip,fft,%ld,0,%s,%ld,%ld,%.6f,%.6e,%.6e\n",
                        (long)N, status, (long)bad, (long)points, ratio, max_abs, max_rel);
                fclose(f);
            }
        }
    }

    printf("================================================================\n");

    if (!a.no_csv && !a.csv.empty()) {
        bool need_header = !file_exists(a.csv);
        FILE *f = fopen(a.csv.c_str(), "a");
        if (f) {
            if (need_header)
                fputs("variant,N,tile_size,npu_avg_us,cpu_avg_us,total_avg_us,total_min_us,total_max_us\n", f);
            fprintf(f, "sip,%ld,0,%.2f,%.2f,%.2f,%.2f,%.2f\n", (long)N, npu_avg, cpu_avg, tot_avg, tot_min, tot_max);
            fclose(f);
        }
    }

    // ---- teardown
    if (workspace) CHECK_ACL(aclrtFree(workspace));
    CHECK_ASD(asdFftDestroy(handle));
    aclDestroyTensor(inTensor);
    aclDestroyTensor(outTensor);
    CHECK_ACL(aclrtFree(inDev));
    CHECK_ACL(aclrtFree(outDev));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(a.device_id));
    CHECK_ACL(aclFinalize());
    return 0;
}
