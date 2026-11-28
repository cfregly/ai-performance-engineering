#include "dynamic_device_workload.cuh"

int main() {
    return dynamic_device::run<dynamic_device::kElements, 512>("optimized");
}
