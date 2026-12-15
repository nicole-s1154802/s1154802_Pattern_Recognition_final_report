# MNIST Handwritten Digit Generation with DCGAN

Author: Nicole (Student ID: 1154802)
Course: EEB532 Pattern Recognition, Final Project (Topic 3: Image Generation)

Goal: Generate handwritten digit images (0-9) with a Deep Convolutional GAN (DCGAN) and study how discriminator capacity (`ndf`), training epochs and learning rate (`lr`) affect the quality and diversity of the generated digits.

Dataset: MNIST handwritten digits, downloaded automatically by `torchvision.datasets.MNIST` into `./data_mnist` (no manual download needed). Source: LeCun et al., http://yann.lecun.com/exdb/mnist/

Split: No train/test split is used. A GAN is an unsupervised generative model, so all 60,000 MNIST training images are used for training. Results are judged by inspecting generated sample grids and the mean `Loss_D` / `Loss_G` per epoch, not by a test accuracy. Images are resized from 28x28 to 64x64 and normalized to [-1, 1].

Packages: Python 3.10 (Conda), PyTorch 2.14.1+cpu, torchvision, matplotlib, numpy. Runs on CPU (Windows), `--workers 0`.

Implementation: Based on the official PyTorch DCGAN example (`examples/dcgan/main.py`), https://github.com/pytorch/examples/tree/main/dcgan

---

## Run

Option submitted: Script

```bash
# 1. Environment
conda create -n python-course python=3.10 -y
conda activate python-course
pip install torch torchvision matplotlib numpy

# 2. Baseline (ndf=16, niter=5, lr=0.0002)
python main.py --dataset mnist --dataroot ./data_mnist --workers 0 --batchSize 128 --ngf 64 --ndf 16 --niter 5 --lr 0.0002 --manualSeed 999 --outf out_mnist_bat128_ngf64_ndf16_iter5

# 3. Discriminator capacity: ndf = 32 and ndf = 64 (same settings otherwise)
python main.py --dataset mnist --dataroot ./data_mnist --workers 0 --batchSize 128 --ngf 64 --ndf 32 --niter 5 --lr 0.0002 --manualSeed 999 --outf out_mnist_bat128_ngf64_ndf32_iter5
python main.py --dataset mnist --dataroot ./data_mnist --workers 0 --batchSize 128 --ngf 64 --ndf 64 --niter 5 --lr 0.0002 --manualSeed 999 --outf out_mnist_bat128_ngf64_ndf64_iter5

# 4. Learning rate comparison: lr = 0.001 (repeat for ndf = 16, 32, 64)
python main.py --dataset mnist --dataroot ./data_mnist --workers 0 --batchSize 128 --ngf 64 --ndf 16 --niter 5 --lr 0.001 --manualSeed 999 --outf out_mnist_bat128_ngf64_ndf16_iter5_lr001
```

Fixed settings for all runs: `batchSize=128`, `ngf=64`, `nz=100`, `niter=5`, `manualSeed=999`, Adam with `beta1=0.5`.

## Review

Test accuracy: Not applicable (generative model, no classification labels are predicted).

Main results (baseline `ndf=16`, `lr=0.0002`):
- Mean `Loss_G` drops from 2.40 to 1.45 in Epoch 1.
- `Loss_D` (~0.93) and `Loss_G` (~1.46) stay stable across Epochs 1-4.
- Digits are blurry at Epoch 0 and clear and recognizable by Epoch 4.

Key findings:
- Larger `ndf` (16 -> 32 -> 64) gives only marginal visual gains within 5 epochs. The lower mean `Loss_D` at `ndf` = 32 and 64 reflects an overly dominant discriminator, so `Loss_D` alone should not be used to judge quality.
- `lr=0.001` forms digit structure earlier (visible at Epoch 0), but with a large discriminator (`ndf=64`) it becomes unstable in later epochs; `lr=0.0002` converges more stably.

Example: `fake_samples_epoch_004.png` in each output folder is a grid of 64 generated digits at Epoch 4 (ndf=16 baseline: clean strokes covering digits 0-9).

Results location:
- Sample grids: `fake_samples_epoch_000.png` ... `fake_samples_epoch_004.png` inside each `--outf` folder.
- Loss curves, sample comparisons and discussion: `final_project_report_s1154802.html` (report page) and `MNIST_DCGAN_Final_Report.pptx` (slides).

## References

1. A. Radford, L. Metz, S. Chintala, "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks," ICLR 2016. arXiv:1511.06434.
2. I. Goodfellow et al., "Generative Adversarial Nets," NeurIPS 2014.
3. Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-Based Learning Applied to Document Recognition," Proc. IEEE, 1998.
