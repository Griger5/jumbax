subroutine cosine_f32(in, out, n) bind(C, name="cosine_f32")
    use, intrinsic :: iso_c_binding, only: c_ptr, c_size_t, c_float, c_f_pointer
    implicit none
    type(c_ptr), value :: in, out
    integer(c_size_t), intent(in), value :: n
    real(c_float), pointer :: in_f(:), out_f(:)

    call c_f_pointer(in, in_f, [n])
    call c_f_pointer(out, out_f, [n])
    out_f = cos(in_f)
end subroutine cosine_f32

subroutine cosine_f64(in, out, n) bind(C, name="cosine_f64")
    use, intrinsic :: iso_c_binding, only: c_ptr, c_size_t, c_double, c_f_pointer
    implicit none
    type(c_ptr), value :: in, out
    integer(c_size_t), intent(in), value :: n
    real(c_double), pointer :: in_f(:), out_f(:)

    call c_f_pointer(in, in_f, [n])
    call c_f_pointer(out, out_f, [n])
    out_f = cos(in_f)
end subroutine cosine_f64