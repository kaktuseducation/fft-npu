# Host FFT libraries on the same input

| library | median (us) | sd (us) | cv % | max abs error vs NumPy | note |
|---|---|---|---|---|---|
| numpy | 58.77 | 7.57 | 12.88 | 0 | numpy pocketfft |

- fftw3: failed: /home/ma-user/anaconda3/envs/fftwenv/lib/libfftw3f.so.3: undefined symbol: fftw_plan_dft_1d

- mkl: mkl_fft not installed (No module named 'mkl_fft'); pip install mkl mkl_fft
