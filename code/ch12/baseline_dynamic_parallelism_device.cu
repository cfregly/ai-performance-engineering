#include "dynamic_device_workload.cuh"

int main() {
    return dynamic_device::run<dynamic_device::kSmallSegment, 32>("baseline");
}
