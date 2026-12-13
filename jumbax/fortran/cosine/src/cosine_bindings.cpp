#include <cstddef>
#include <type_traits>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

template <typename T = float>
using Array = nb::ndarray<T, nb::c_contig>;

extern "C" {

void cosine_f32(const float *in, float *out, std::size_t n);
void cosine_f64(const double *in, double *out, std::size_t n);

}

template <typename T>
void cosine(Array<const T> in, Array<T> out) {
    if constexpr (std::is_same_v<T, float>) {
        cosine_f32(in.data(), out.data(), in.size());
    } else {
        cosine_f64(in.data(), out.data(), in.size());
    }
}

NB_MODULE(fortran_cosine_ext, m) {
    m.def("cosine", &cosine<float>);
    m.def("cosine", &cosine<double>);
}