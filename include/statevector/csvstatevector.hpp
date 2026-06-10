#ifndef FAST_SIMULATOR_CSVSTATEVECTOR_HDR
#define FAST_SIMULATOR_CSVSTATEVECTOR_HDR

#include "statevector/base.hpp"

template <typename scalar_type>
class CSVStateVector : public BaseStateVector<scalar_type> {
    public:
        using BaseStateVector<scalar_type>::BaseStateVector;
        
    protected:
};

#endif // FAST_SIMULATOR_CSVSTATEVECTOR_HDR