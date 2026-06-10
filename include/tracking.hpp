#ifndef FAST_SIMULATOR_TRACKING_HDR
#define FAST_SIMULATOR_TRACKING_HDR

#include <map>
#include <vector>
#include <utility>

/**
 * @brief Class to help perform ER Tracking 
 * This class is used to modularize ER tracking - which should be usable outside of the context of 
 * a QuantumCircuit. 
 * Essentially it just has a dictionary under the hood, tracking the number of occurences of each T
 */
template <typename T>
class SampleTracker{
    public:
        SampleTracker() : occurences() {}

        SampleTracker(SampleTracker const& other) : occurences(other.occurences) {}

        SampleTracker(SampleTracker&& other) : occurences(std::move(other.occurences)) {}

        SampleTracker& operator= (SampleTracker const& other) {
            occurences = other.occurences;
            return *this;
        }

        SampleTracker& operator= (SampleTracker&& other) {
            occurences = std::move(other.occurences);
            return *this;
        }

        std::map<T, int> const& get_occurences() const {
            return occurences;
        }

        void operator() (T&& sample) {
            add_sample(std::forward<T>(sample));
        }

    private:
        std::map<T,int> occurences;

        
        void add_sample(T&& sample) {
            if (occurences.find(sample) == occurences.end()) {
                occurences[std::forward<T>(sample)] = 1;
            } else {
                occurences[std::forward<T>(sample)] += 1;
            }
        }
};

#endif // FAST_SIMULATOR_TRACKING_HDR