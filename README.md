# การสร้างภาพดอกไม้ด้วยโมเดล DCGAN (Deep Convolutional Generative Adversarial Network)

## ประเด็นหลักที่น่าสนใจของโครงงาน
ดอกไม้เป็นชุดข้อมูลที่มีความหลากหลายด้านรูปร่าง/สี/พื้นหลัง จึงเป็นตัวอย่างที่ดีสำหรับทดสอบความสามารถของ GAN ในการเรียนรู้ลักษณะเชิงโครงสร้างและเชิงเนื้อสี (texture/color) และลักษณะที่อาจเกิดขึ้นได้กับดอกไม้แต่ละชนิด
## ทำไมหัวข้อนี้จึงต้องใช้ deep learning ในการแก้ปัญหา
การสร้างภาพความละเอียดสูงและมีรายละเอียดเชิงเท็กซ์เจอร์ต้องการโมเดลที่สามารถจับความสัมพันธ์เชิงซ้อน (high-dimensional) ระหว่างพิกเซล โดยแบบจำลองคลาสสิก (เช่น GMM แบบพื้นฐาน, PCA-based synthesis, หรือวิธี rule-based) มักไม่สามารถสร้างรายละเอียดธรรมชาติได้ดีเท่าระบบ CNN หรือ GAN ข้อเด่นของ GAN (โดยเฉพาะ DCGAN)

มีข้อเด่นคือสร้างภาพที่คมและรายละเอียดดีเมื่อเทรนสำเร็จ

มีข้อด้อยคือเทรนไม่เสถียรเกิด mode collapse, oscillation ต้องปรับ hyperparameter/strategy (เช่น TTUR, แก้ loss, ใช้ WGAN-GP ฯลฯ) เพื่อให้ stable
## สถาปัตยกรรม deep learning ที่ใช้
สถาปัตยกรรม DCGAN - ประกอบด้วย 2 โมดูลหลัก
- Generator ทำหน้าที่แปลง latent noise (เวกเตอร์สุ่ม) ให้เหมือนภาพจริง ขนาด 64×64 โดยเป็นกระบวนการขยายขนาดทีละขั้นผ่านการ Deconvolution และเรียนรู้วิธีที่หลอกให้ Discriminator คิดว่าภาพจริง
- Discriminator ทำหน้าที่ตรวจจับให้ได้ว่าภาพไหนเป็นภาพจริงหรือภาพที่ Generator สร้างขึ้นโดยการลดขนาดภาพผ่าน Convolution เพื่อดึง feature ที่สำคัญออกมา
## การทำงานของโปรแกรม
ติดตั้งไลบรารีต่างๆหากยังไม่มี
```
!pip install torch torchvision tqdm pillow kagglehub matplotlib
```
โหลดชุดข้อมูล (dataset) จาก Kaggle เป็นหมวดหมู่รูปดอกไม้ต่างๆ เป็นตัวอย่างที่ใช้บ่อยบน ใช้ง่ายสำหรับโครงงานเล็กๆ
```
import kagglehub
import os


# Download dataset (imsparsh/flowers-dataset)
path = kagglehub.dataset_download("imsparsh/flowers-dataset")
print("Path to dataset files:", path)


# Set dataset root
data_root = path
```
ตรวจสอบความถูกต้องของ dataset และดูตัวอย่างภาพที่ใช้
```
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import torchvision


# Define transform
transform = transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# Load dataset for preview
preview_dataset = datasets.ImageFolder(root=data_root, transform=transform)
preview_loader = DataLoader(preview_dataset, batch_size=16, shuffle=True)


# Get a batch
images, _ = next(iter(preview_loader))


# Denormalize
images = images * 0.5 + 0.5  # convert back to [0, 1]


grid = np.transpose(torchvision.utils.make_grid(images, nrow=4).numpy(), (1, 2, 0))
plt.figure(figsize=(6,6))
plt.imshow(grid)
plt.axis('off')
plt.title('Sample Flower Images')
plt.show()
```
Import ไลบรารีเพื่อกำหนดโมเดล
```
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
from tqdm import tqdm
```
กำหนดคลาส Generator ของโมเดล
```
class Generator(nn.Module):
    def __init__(self, nz, ngf, nc):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),


            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),


            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),


            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),


            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
        )


    def forward(self, input):
        return self.main(input)
```
กำหนดคลาส Discriminator ของโมเดล
```
class Discriminator(nn.Module):
    def __init__(self, nc, ndf):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),


            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),


            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),


            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),


            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )


    def forward(self, input):
        return self.main(input)
```
เทรนโมเดลและรายงานผลสำหรับแต่ละ batch มีการ
- อัปเดต D: คำนวณ loss จาก real และ fake (G(noise) → D(fake.detach())) → backward → optimizerD.step()
- อัปเดต G: สร้าง fake อีกครั้ง → ส่งเข้า D → ให้ label เป็น real → คำนวณ loss → backward → optimizerG.step()

และบันทึก sample images (fixed_noise) และ checkpoint รุ่นทุก N epoch
ในการเทรนใช้ mini-batch SGD (Adam) แยก optimizer สำหรับ G และ D
Loss function ใช้ BCEWithLogitsLoss (หรือ BCE + sigmoid) โดยตัว generator พยายามทำให้ discriminator จัดว่า fake เป็น real.
> [!NOTE]
> โครงงานนี้ทำตัวอย่างมาให้เห็นรูปร่างคล่าวๆ ประสิทธิภาพของการสร้างภาพจากโมเดลขึ้นอยู่กับจำนวน Epoch โดยส่วนมาก จึงอาจใช้ทรัพยากรมากเป็นพิเศษ หากต้องการรูปเสมือนกับที่ได้จาก dataset (200 Epoch ใช้เวลาเทรนประมาณ 30 นาที)
```
import os
os.makedirs('outputs/samples', exist_ok=True)


G_losses, D_losses = [], []


for epoch in range(epochs):
    for i, data in enumerate(tqdm(dataloader)):
        # Update Discriminator
        netD.zero_grad()
        real = data[0].to(device)
        b_size = real.size(0)
        label = torch.full((b_size,), 1., dtype=torch.float, device=device)
        output = netD(real).view(-1)
        errD_real = criterion(output, label)
        errD_real.backward()


        noise = torch.randn(b_size, nz, 1, 1, device=device)
        fake = netG(noise)
        label.fill_(0.)
        output = netD(fake.detach()).view(-1)
        errD_fake = criterion(output, label)
        errD_fake.backward()
        optimizerD.step()


        # Update Generator
        netG.zero_grad()
        label.fill_(1.)
        output = netD(fake).view(-1)
        errG = criterion(output, label)
        errG.backward()
        optimizerG.step()


    G_losses.append(errG.item())
    D_losses.append(errD_real.item() + errD_fake.item())


    # Save sample
    with torch.no_grad():
        fake = netG(fixed_noise).detach().cpu()
    vutils.save_image(fake, f'outputs/samples/epoch_{epoch+1:03d}.png', normalize=True)


    print(f'Epoch [{epoch+1}/{epochs}]\tLoss_D: {D_losses[-1]:.4f}\tLoss_G: {G_losses[-1]:.4f}')
```
แสดงผลประสิทธิภาพ (D loss & G loss) ของโมเดลในแต่ละ Epoch ในรูปกราฟ
```
plt.figure(figsize=(8,4))
plt.plot(G_losses, label='Generator Loss')
plt.plot(D_losses, label='Discriminator Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training Losses')
plt.show()
```
ทำการสั่งให้โมเดลสร้างภาพดอกไม้ขึ้นมา
```
with torch.no_grad():
    fake = netG(fixed_noise).detach().cpu()


plt.figure(figsize=(8,8))
plt.axis('off')
plt.title('Generated Flower Images')
plt.imshow(np.transpose(vutils.make_grid(fake, padding=2, normalize=True).numpy(), (1,2,0)))
plt.show()
```
## บทความอ้างอิงและงานที่เกี่ยวข้อง
Goodfellow et al., 2014 - Generative Adversarial Networks (GAN): งานแนะนำไอเดีย adversarial training (generator vs discriminator) เป็นรากฐานของงานทั้งหมดที่เกี่ยวกับ GANs

Radford, Metz & Chintala, 2015 - Unsupervised Representation Learning with DCGANs: นำเสนอรูปแบบเฉพาะ (DCGAN) ที่ทำให้ GAN กับ convolutional networks ทำงานได้ดีขึ้นในงานภาพ (ข้อแนะนำเช่น weight init, BN, ReLU/Tanh/LeakyReLU choices) งานนี้เป็นแนวทางสถาปัตยกรรมที่เราใช้

Heusel et al., 2017 - TTUR & FID เสนอ TTUR (two time-scale update rule): เพื่อเพิ่มเสถียรภาพการฝึก และแนะนำ FID (Fréchet Inception Distance) เป็น metric ประเมินภาพซึ่งถูกใช้อย่างกว้างขวาง

Oxford / VGG Flowers datasets: ชุดข้อมูลมาตรฐาน (17 และ 102 classes) สำหรับงานดอกไม้ เหมาะสำหรับทดลองและเปรียบเทียบผลกับงานวิจัยอื่น ๆ
