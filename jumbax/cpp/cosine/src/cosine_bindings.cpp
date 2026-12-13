// jumbax/cpp/cosine/src/cosine_bindings.cpp
#include <cmath>
#include <cstddef>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

template <typename T>
using Array = nb::ndarray<T, nb::c_contig>;

template <typename T>
void cosine(Array<const T> in, Array<T> out) {
    for (std::size_t i = 0; i < in.size(); ++i) {
        out.data()[i] = std::cos(in.data()[i]);
    }
}

NB_MODULE(cpp_cosine_ext, m) {
    m.def("cosine", &cosine<float>);
    m.def("cosine", &cosine<double>);
}