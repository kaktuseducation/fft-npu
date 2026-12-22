# Host FFT libraries on the same input

| library | median (us) | sd (us) | cv % | max abs error vs NumPy | note |
|---|---|---|---|---|---|
| numpy | 26529.41 | 919.25 | 3.47 | 0 | numpy pocketfft |
| fftw3 | 6879.02 | 157.82 | 2.29 | 0.000332 | fftw3 (single precision) |

- mkl: mkl_fft not installed (No module named 'mkl_fft'); pip install mkl mkl_fft
