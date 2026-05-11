@echo off
set CUDA_VISIBLE_DEVICES=0
set CUDA_DEVICE_ORDER=PCI_BUS_ID

cd /d "%~dp0.."
python -m med_ddpm.training.train_brats_constrained ^
    -i   "..\datasets\brats2021\seg\" ^
    -t1  "..\datasets\brats2021\t1\" ^
    -t2  "..\datasets\brats2021\t1ce\" ^
    -t3  "..\datasets\brats2021\t2\" ^
    -t4  "..\datasets\brats2021\flair\" ^
    --input_size 192 ^
    --depth_size 144 ^
    --num_channels 64 ^
    --num_res_blocks 2 ^
    --num_heads 4 ^
    --train_batch_size 1 ^
    --train_lr 1e-5 ^
    --train_steps 100000 ^
    --gradient_accumulate_every 2 ^
    --save_and_sample_every 1000 ^
    --results_folder "..\results\med-ddpm" ^
    --with_condition ^
    --lambda_mass 0.05 ^
    --lambda_vessel 0.02 ^
    --pretrained_path "..\models\model_brats.pt"

pause
