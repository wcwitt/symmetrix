#pragma once
#include <map>
#include <memory>
#include <string>

template<class T> class NequIPFoundation;
struct NequIPMetal {
    virtual ~NequIPMetal() = default;
    virtual void run(NequIPFoundation<float>&, std::map<std::string, double>&) = 0;
};
std::unique_ptr<NequIPMetal> make_nequip_metal(NequIPFoundation<float>&, std::map<std::string, double>&);
