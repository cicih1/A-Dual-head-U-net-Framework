import os
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

data_transform = {
    "train": transforms.Compose([transforms.ToTensor(),
                                 transforms.Normalize((0.5, ), (0.5, ))]),
    "test": transforms.Compose([transforms.ToTensor()])
}

class Data_Loader(Dataset):
    def __init__(self, root, transforms_train=data_transform['train'], transforms_test=data_transform['test']):
        imgs = os.listdir(root)
        self.imgs = [root + '/' + img for img in imgs]
        self.transforms_train = transforms_train
        self.transforms_test = transforms_test

    def __getitem__(self, index):
        image_path = self.imgs[index]
        label_path = image_path.replace('image', 'label').replace('jpg', 'png')

        image = Image.open(image_path)
        label = Image.open(label_path)

        image = self.transforms_train(image)

        label = self.transforms_test(label)
        label[label > 0] = 1    # 确保为严格二值图像

        return image, label

    def __len__(self):
        return len(self.imgs)
