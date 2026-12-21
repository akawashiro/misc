#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <time.h>
#include <vector>

constexpr int64_t PERIOD_NS = 20'000'000LL; // 20 ms
constexpr int DURATION_SEC = 3;
constexpr int NUM_SAMPLES =
    DURATION_SEC * 1'000'000'000LL / PERIOD_NS;

static int64_t to_ns(const timespec& t)
{
    return static_cast<int64_t>(t.tv_sec) * 1'000'000'000LL
         + t.tv_nsec;
}

static timespec to_timespec(int64_t ns)
{
    return {
        .tv_sec = static_cast<time_t>(ns / 1'000'000'000LL),
        .tv_nsec = static_cast<long>(ns % 1'000'000'000LL),
    };
}

int main()
{
    std::vector<double> lateness_us;
    lateness_us.reserve(NUM_SAMPLES);

    timespec start{};
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
        perror("clock_gettime");
        return 1;
    }

    const int64_t start_ns = to_ns(start);

    for (int i = 0; i < NUM_SAMPLES; ++i) {
        const int64_t target_ns =
            start_ns + static_cast<int64_t>(i + 1) * PERIOD_NS;

        const timespec target = to_timespec(target_ns);

        int ret;
        do {
            ret = clock_nanosleep(
                CLOCK_MONOTONIC,
                TIMER_ABSTIME,
                &target,
                nullptr);
        } while (ret == EINTR);

        if (ret != 0) {
            errno = ret;
            perror("clock_nanosleep");
            return 1;
        }

        timespec now{};
        if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
            perror("clock_gettime");
            return 1;
        }

        const int64_t actual_ns = to_ns(now);
        const double us =
            static_cast<double>(actual_ns - target_ns) / 1000.0;

        lateness_us.push_back(us);

        std::printf(
            "%4d  target=%8.3f ms  actual=%8.3f ms  lateness=%9.3f us\n",
            i + 1,
            static_cast<double>(target_ns - start_ns) / 1e6,
            static_cast<double>(actual_ns - start_ns) / 1e6,
            us);
    }

    const double sum =
        std::accumulate(lateness_us.begin(), lateness_us.end(), 0.0);

    const double mean = sum / lateness_us.size();

    double variance = 0.0;
    for (double x : lateness_us) {
        const double d = x - mean;
        variance += d * d;
    }
    variance /= lateness_us.size();

    const double stddev = std::sqrt(variance);

    const auto [min_it, max_it] =
        std::minmax_element(lateness_us.begin(), lateness_us.end());

    std::printf("\n");
    std::printf("samples  : %zu\n", lateness_us.size());
    std::printf("period   : %.3f ms\n", PERIOD_NS / 1e6);
    std::printf("mean     : %.3f us\n", mean);
    std::printf("variance : %.3f us^2\n", variance);
    std::printf("stddev   : %.3f us\n", stddev);
    std::printf("min      : %.3f us\n", *min_it);
    std::printf("max      : %.3f us\n", *max_it);

    return 0;
}
