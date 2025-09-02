REM '8. Enable All upscale 2'
python main.py ^
    --work test ^
    --data-root ../../datasets/superres ^
    --resume ./logs/lightning_logs/version_8/checkpoints/last.ckpt ^
    --upscale-factor 4 ^
    --upsampler saupsample ^
    --ssim-loss 0.3
