# Host FFT libraries on the same input

| library | median (us) | sd (us) | cv % | max abs error vs NumPy | note |
|---|---|---|---|---|---|
| numpy | 23961.33 | 1212.25 | 5.06 | 0 | numpy pocketfft |
| fftw3 | 6404.69 | 172.43 | 2.69 | 0.000332 | fftw3 (single precision) |

- mkl: mkl_fft not installed (No module named 'mkl_fft'); pip install mkl mkl_fft
