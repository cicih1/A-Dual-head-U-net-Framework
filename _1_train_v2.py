from utils.model import UNet
from utils.dataset import Data_Loader
from torch import optim
import torch.nn as nn
import torch
from torch.utils.data import DataLoader, random_split
import time
from tqdm import tqdm
import os

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True


def train_model(net, train_loader, test_loader, criterion, optimizer, num_epochs, device, save_path):
    best_acc = 0.0

    for epoch in range(num_epochs):
        net.train()  # 训练模式
        running_loss = 0.0
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')

        for image, label in train_bar:
            image, label = image.to(device), label.to(device)

            optimizer.zero_grad()  # 梯度清零   
            pred = net(image)  # 前向传播
            loss = criterion(pred, label)  # 计算损失
            loss.backward()  # 反向传播
            optimizer.step()  # 梯度下降

            running_loss += loss.item()  # 计算损失和，之后求平均值
            train_bar.set_postfix({'loss': f'{loss.item():.3f}'})

        net.eval()  # 测试模式
        acc = 0.0
        total = 0

        with torch.no_grad():
            test_bar = tqdm(test_loader, desc='Testing')
            for test_image, test_label in test_bar:
                test_image, test_label = test_image.to(device), test_label.to(device)

                outputs = net(test_image)
                outputs = (outputs >=0).float()

                acc += (outputs == test_label).sum().item() / (test_label.size(2) * test_label.size(3))
                total += test_label.size(0)  # 考虑到batch_size

            accurate = acc / total
            print(f'Epoch [{epoch+1}/{num_epochs}] Loss: {running_loss/len(train_loader):.3f} Accuracy: {accurate*100:.2f}%')

            if accurate > best_acc:
                best_acc = accurate
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': net.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }, save_path)
                print(f'New best model saved! Accuracy: {best_acc*100:.2f}%')

    return best_acc


def main():
    MODE = 'vessel'
    # MODE = 'catheter'
    NUM_EPOCHS = 20
    BATCH_SIZE = 1
    LEARNING_RATE = 1e-5
    TRAIN_SPLIT = 0.8

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed()
    print(f'Using device: {device}')

    full_dataset = Data_Loader(f'D:\Research\pose_state_robot_1\code\data\data\data_{MODE}/image')
    dataset_size = len(full_dataset)
    train_size = int(TRAIN_SPLIT * dataset_size)
    test_size = dataset_size - train_size

    trainset, testset = random_split(full_dataset, [train_size, test_size],
                                     generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(testset, batch_size=BATCH_SIZE)

    print(f'Total dataset size: {dataset_size}')
    print(f'Training set size: {len(trainset)}')
    print(f'Test set size: {len(testset)}')

    net = UNet(in_channels=1, num_classes=1).to(device)
    optimizer = optim.RMSprop(net.parameters(), lr=LEARNING_RATE, weight_decay=1e-8, momentum=0.9)
    criterion = nn.BCEWithLogitsLoss()

    save_path = f'F:/TJU/robot/stream/data/{MODE}.pth'
    start_time = time.time()

    best_acc = train_model(net, train_loader, test_loader, criterion, optimizer, NUM_EPOCHS, device, save_path)

    total_time = time.time() - start_time
    print(f'\nTraining completed in {total_time / 60:.2f} minutes')
    print(f'Best accuracy: {best_acc * 100:.2f}%')


if __name__ == '__main__':
    main()
