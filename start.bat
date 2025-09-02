REM '9. Enable All up1-2-4'
python main.py ^
    --work fit ^
    --data-root ../../datasets/superres ^
    --resume ./logs/lightning_logs/version_8/checkpoints/last.ckpt ^
    --upscale-factor 4 ^
    --upsampler saupsample ^
    --batch-size 1 ^
    --grad_freq 2 ^
    --ssim-loss 0.3

