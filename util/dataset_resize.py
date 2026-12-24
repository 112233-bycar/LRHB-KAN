from util.utils import *
from util.data_adapter import DataAdapter
from torchvision.transforms.functional import InterpolationMode
import os
from torchvision.transforms.functional import resize, to_pil_image  # type: ignore
from torch.utils.data import Dataset



class TrainSetLoader_Re_Pad(Dataset):
    def __init__(self, dataset_dir, dataset_name, patch_size, img_norm_cfg=None, data_config="configs/data.json"):
        super(TrainSetLoader_Re_Pad).__init__()
        self.dataset_name = dataset_name
        self.dataset_dir = dataset_dir + '/' + dataset_name
        self.patch_size = patch_size
        self.adapter = DataAdapter(data_config, dataset_name)
        self.train_list, self.skipped = self.adapter.usable_ids("train")
        if self.skipped: print("Excluded training samples:", self.skipped)
        if img_norm_cfg == None:
            self.img_norm_cfg = get_img_norm_cfg(dataset_name, dataset_dir)
        else:
            self.img_norm_cfg = img_norm_cfg
        self.tranform = augumentation()

    def __getitem__(self, idx):
        img, mask = self.adapter.load(self.train_list[idx])
        img = Normalized(img, self.img_norm_cfg)
        h,w = img.shape
        target_size = PadImg_len(h, w, self.patch_size)
        input_image = np.array(resize(Image.fromarray(img.astype(np.float32)), target_size, interpolation=InterpolationMode.BILINEAR))
        input_mask = np.array(resize(Image.fromarray(mask.astype(np.float32)), target_size, interpolation=InterpolationMode.NEAREST))

        img_patch, mask_patch = self.tranform(input_image, input_mask)  # 数据翻转增强
        img_patch, mask_patch = img_patch[np.newaxis, :], mask_patch[np.newaxis, :]  # 升维
        img_patch = torch.from_numpy(np.ascontiguousarray(img_patch))  # numpy 转tensor
        mask_patch = torch.from_numpy(np.ascontiguousarray(mask_patch))  # numpy 转tensor
        img_patch = preprocess(self.patch_size, img_patch)
        mask_patch = preprocess(self.patch_size, mask_patch)

        return img_patch, mask_patch

    def __len__(self):
        return len(self.train_list)




class TestSetLoader_Re_Pad(Dataset):
    def __init__(self, dataset_dir, train_dataset_name, test_dataset_name, patch_size_eva, img_norm_cfg=None, data_config="configs/data.json"):
        super(TestSetLoader_Re_Pad).__init__()
        self.dataset_dir = dataset_dir + '/' + test_dataset_name
        self.patch_size_eva = patch_size_eva
        self.adapter = DataAdapter(data_config, test_dataset_name)
        self.test_list, self.skipped = self.adapter.usable_ids("test")
        if self.skipped: print("Excluded test samples:", self.skipped)
        if img_norm_cfg == None:
            self.img_norm_cfg = get_img_norm_cfg(train_dataset_name, dataset_dir)
        else:
            self.img_norm_cfg = img_norm_cfg

    def __getitem__(self, idx):
        img, mask = self.adapter.load(self.test_list[idx])
        img = Normalized(img, self.img_norm_cfg)
        h, w = img.shape
        target_size = PadImg_len(h, w, self.patch_size_eva)
        input_image = np.array(resize(Image.fromarray(img.astype(np.float32)), target_size))


        img, mask = input_image[np.newaxis, :], mask[np.newaxis, :]
        img = torch.from_numpy(np.ascontiguousarray(img))
        mask = torch.from_numpy(np.ascontiguousarray(mask))
        img = preprocess(self.patch_size_eva, img)


        return img, mask, target_size, [h, w], self.test_list[idx]

    def __len__(self):
        return len(self.test_list)




class augumentation(object):
    def __call__(self, input, target):
        if random.random() < 0.5:  # 水平反转
            input = input[::-1, :]
            target = target[::-1, :]
        if random.random() < 0.5:  # 垂直反转
            input = input[:, ::-1]
            target = target[:, ::-1]
        if random.random() < 0.5:  # 转置反转
            input = input.transpose(1, 0)
            target = target.transpose(1, 0)
        return input, target
