REM '1. Enable All'
python main.py ^
    --work fit ^
    --data-root ../../datasets/superres ^
    --upscale-factor 4 ^
    --upsampler saupsample ^
    --ssim-loss 0.3

REM '2. Disable all'
python main.py ^
    --work fit ^
    --data-root ../../datasets/superres ^
    --upscale-factor 4 ^
    --mlla-disable ^
    --fft-disable ^
    --gate-disable ^
    --upsampler pixelshuffledirect

REM '3. Enable MLLA'
python main.py ^
    --work fit ^
    --data-root ../../datasets/superres ^
    --upscale-factor 4 ^
    --fft-disable ^
    --gate-disable ^
    --upsampler pixelshuffledirect

REM '4. Enable FFT'
python main.py ^
    --work fit ^
    --data-root ../../datasets/superres ^
    --upscale-factor 4 ^
    --mlla-disable ^
    --gate-disable ^
    --upsampler pixelshuffledirect
    
REM '5. Enable MLLA FFT'
python main.py ^
    --work fit ^
    --data-root ../../datasets/superres ^
    --upscale-factor 4 ^
    --gate-disable ^
    --upsampler pixelshuffledirect

REM '6. Enable MLLA FFT Gate'
python main.py ^
    --work fit ^
    --data-root ../../datasets/superres ^
    --upscale-factor 4 ^
    --upsampler pixelshuffledirect
    
REM '7. Enable MLLA FFT Gate SAUP'
python main.py ^
    --work fit ^
    --data-root ../../datasets/superres ^
    --upscale-factor 4 ^
    --upsampler saupsample
    
REM '8. Enable All upscale 2'
python main.py ^
    --work fit ^
    --data-root ../../datasets/superres ^
    --upscale-factor 2 ^
    --upsampler saupsample ^
    --ssim-loss 0.3

REM '9. Enable All up1-2-4'
python main.py ^
    --work fit ^
    --data-root ../../datasets/superres ^
    --
    --upscale-factor 4 ^
    --upsampler saupsample ^
    --ssim-loss 0.3