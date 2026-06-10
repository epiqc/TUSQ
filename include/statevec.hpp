#ifndef FAST_SIMULATOR_STATEVECTOR_HDR
#define FAST_SIMULATOR_STATEVECTOR_HDR

#ifdef USE_CUSTATEVEC
    #include "statevector/csvstatevector.hpp"
    template <typename T>
    using StateVector = CSVStateVector<T>;
#elif defined(USE_CUTENSORNET)
    #include "statevector/ctnstatevector.hpp"
    template <typename T>
    using StateVector = CTNStateVector<T>;
#elif defined(USE_DISTRIBUTED_CUSTATEVEC)
    #include "statevector/dist_csvstatevector.hpp"
    template <typename T>
    using StateVector = DistCSVStateVector<T>;
#endif

#endif // FAST_SIMULATOR_STATEVECTOR_HDR