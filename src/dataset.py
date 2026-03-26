"""
Dataset class for unCLIP-KD distillation.
Loads real images paired with unCLIP-generated images and their CLIP embeddings.
"""

import os
import torch
import glob
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from collections import defaultdict


def get_oxford_flowers_class_map():
    """
    Returns a mapping from OxfordFlowers folder names to original class IDs.
    """
    raw_map = {
        "21": "fire lily", "3": "canterbury bells", "45": "bolero deep blue", "1": "pink primrose", "34": "mexican aster",
        "27": "prince of wales feathers", "7": "moon orchid", "16": "globe-flower", "25": "grape hyacinth", "26": "corn poppy",
        "79": "toad lily", "39": "siam tulip", "24": "red ginger", "67": "spring crocus", "35": "alpine sea holly",
        "32": "garden phlox", "10": "globe thistle", "6": "tiger lily", "93": "ball moss", "33": "love in the mist",
        "9": "monkshood", "102": "blackberry lily", "14": "spear thistle", "19": "balloon flower", "100": "blanket flower",
        "13": "king protea", "49": "oxeye daisy", "15": "yellow iris", "61": "cautleya spicata", "31": "carnation",
        "64": "silverbush", "68": "bearded iris", "63": "black-eyed susan", "69": "windflower", "62": "japanese anenone",
        "20": "giant white arum lily", "38": "great masterwort", "4": "sweet pea", "86": "tree mallow", "101": "trumpet creeper",
        "42": "daffodil", "22": "pincushion flower", "2": "hard-leaved pocket orchid", "54": "sunflower", "66": "osteospermum",
        "70": "tree poppy", "85": "desert-rose", "99": "bromelia", "87": "magnolia", "5": "english marigold",
        "92": "bee balm", "28": "stemless gentian", "97": "mallow", "57": "gaura", "40": "lenten rose", "47": "marigold",
        "59": "orange dahlia", "48": "buttercup", "55": "pelargonium", "36": "ruby-lipped cattleya", "91": "hippeastrum",
        "29": "artichoke", "71": "gazania", "90": "canna lily", "18": "peruvian lily", "98": "mexican petunia",
        "8": "bird of paradise", "30": "sweet william", "17": "purple coneflower", "52": "wild pansy", "84": "columbine",
        "12": "colt's foot", "11": "snapdragon", "96": "camellia", "23": "fritillary", "50": "common dandelion",
        "44": "poinsettia", "51": "petunia", "56": "bishop of llandaff", "37": "cape flower", "46": "wallflower",
        "81": "frangipani", "74": "rose", "65": "californian poppy", "80": "anthurium", "76": "morning glory",
        "94": "bougainvillea", "95": "clematis", "58": "geranium", "75": "thorn apple", "41": "barbeton daisy",
        "82": "cyclamen", "83": "water lily", "88": "watercress", "89": "foxglove", "43": "sword lily",
        "78": "lotus", "72": "azalea", "60": "common tulip", "73": "passion flower", "77": "hibiscus", "53": "primula"
    }
    return {name.replace(' ', '_').replace('-', '_'): int(id_str) for id_str, name in raw_map.items()}


class UnclipAndRealDataset(Dataset):
    """
    Dataset that loads real images, unCLIP-generated images, and their CLIP embeddings.

    For 'train' split: loads both real and generated images with embeddings.
    For 'val' split: loads only real images with dummy embeddings.
    """
    def __init__(self, root_dir: str, dataset_name: str, split: str, transform=None,
                 embedding_dim=1024, num_gen_images_per_real=1, unclip_dataset_suffix='_unclip'):
        self.root_dir = root_dir
        self.dataset_name = dataset_name
        self.split = split
        self.transform = transform
        self.embedding_dim = embedding_dim
        self.num_gen_images_per_real = num_gen_images_per_real
        self.unclip_dataset_suffix = unclip_dataset_suffix

        self.real_images_path = os.path.join(self.root_dir, self.dataset_name, self.split)

        self.classes = sorted([d for d in os.listdir(self.real_images_path)
                               if os.path.isdir(os.path.join(self.real_images_path, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        self.samples = self._create_samples()

    def _create_samples(self):
        samples = []
        print(f"Building samples for '{self.split}' split...")

        if self.split.startswith('train'):
            print(f"Adding up to {self.num_gen_images_per_real} generated image(s) per real image. "
                  f"(0 = no generated images)")

            # Determine the unclip directory name
            unclip_dir_name = f"{self.dataset_name}{self.unclip_dataset_suffix}"
            if self.split != 'train' and self.split.startswith('train_'):
                subset_suffix = self.split[len('train'):]
                candidate_dir = f"{self.dataset_name}_unclip{subset_suffix}"
                candidate_path = os.path.join(self.root_dir, candidate_dir)
                if os.path.isdir(candidate_path):
                    unclip_dir_name = candidate_dir
                    print(f"Found subset-specific generated image folder: {candidate_dir}")
                else:
                    print(f"Subset folder '{candidate_dir}' not found, using default '{unclip_dir_name}'.")

            unclip_images_path = os.path.join(self.root_dir, unclip_dir_name, "unclip")
            unclip_embeddings_path = os.path.join(self.root_dir, unclip_dir_name, "unclip_embeddings")

            # Build index of generated images
            all_gen_images = glob.glob(os.path.join(unclip_images_path, 'class_*.png'))
            gen_map = defaultdict(list)
            print("Building generated image index...")
            for path in tqdm(all_gen_images, desc="Indexing"):
                basename = os.path.basename(path)
                try:
                    parts = basename.replace('.png', '').split('_')
                    class_id_1based = int(parts[1])
                    real_basename = '_'.join(parts[2:-1])
                    if not real_basename:
                        continue
                    gen_map[(class_id_1based, real_basename)].append(path)
                except (IndexError, ValueError):
                    print(f"[Warning] Skipping invalid filename: {basename}")

            # Handle OxfordFlowers ID mapping
            is_oxford = (self.dataset_name == 'OxfordFlowers')
            use_oxford_legacy_ids = False
            if is_oxford:
                folder_to_class_id_map = get_oxford_flowers_class_map()
                first_class_name = self.classes[0]
                first_class_real_basenames = set()
                first_class_dir = os.path.join(self.real_images_path, first_class_name)
                for f in os.listdir(first_class_dir):
                    bn, _ = os.path.splitext(f)
                    first_class_real_basenames.add(bn)

                class_001_gen_basenames = set()
                for key in gen_map.keys():
                    if key[0] == 1:
                        class_001_gen_basenames.add(key[1])

                overlap = first_class_real_basenames & class_001_gen_basenames
                if len(overlap) > 0:
                    use_oxford_legacy_ids = False
                    print(f"OxfordFlowers: Detected alphabetical ID scheme "
                          f"({len(overlap)} common basenames between class_001 and '{first_class_name}')")
                else:
                    use_oxford_legacy_ids = True
                    print(f"OxfordFlowers: Detected legacy ID scheme "
                          f"(no common basenames between class_001 and '{first_class_name}')")

            # Map real images to generated images
            print("Mapping real images to generated images...")
            for class_idx_alpha, class_name in enumerate(tqdm(self.classes, desc="Scanning classes")):
                if use_oxford_legacy_ids:
                    class_id_1based = folder_to_class_id_map.get(class_name)
                    if not class_id_1based:
                        continue
                else:
                    class_id_1based = class_idx_alpha + 1

                class_dir = os.path.join(self.real_images_path, class_name)
                for real_image_filename in os.listdir(class_dir):
                    real_basename, _ = os.path.splitext(real_image_filename)
                    key = (class_id_1based, real_basename)

                    generated_image_paths = sorted(gen_map.get(key, []))
                    num_available = len(generated_image_paths)

                    # Skip real images with no corresponding generated images
                    if num_available == 0:
                        continue

                    # Always add the real image
                    real_image_path = os.path.join(class_dir, real_image_filename)
                    first_emb_path = os.path.join(
                        unclip_embeddings_path,
                        f"{os.path.splitext(os.path.basename(generated_image_paths[0]))[0]}.pt"
                    )
                    samples.append((real_image_path, self.class_to_idx[class_name], first_emb_path, True))

                    # Add generated images if requested
                    num_to_take = self.num_gen_images_per_real
                    if num_to_take > 0:
                        if num_to_take > num_available:
                            paths_to_add = generated_image_paths
                        else:
                            paths_to_add = generated_image_paths[:num_to_take]

                        for gen_path in paths_to_add:
                            emb_path = os.path.join(
                                unclip_embeddings_path,
                                f"{os.path.splitext(os.path.basename(gen_path))[0]}.pt"
                            )
                            samples.append((gen_path, self.class_to_idx[class_name], emb_path, False))

        elif self.split == 'val':
            # Validation: real images only
            for class_name in self.classes:
                class_dir = os.path.join(self.real_images_path, class_name)
                for real_image_filename in os.listdir(class_dir):
                    real_image_path = os.path.join(class_dir, real_image_filename)
                    samples.append((real_image_path, self.class_to_idx[class_name], None, True))

        print(f"Done. Found {len(samples):,} total samples.")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, label, embedding_path, is_real = self.samples[idx]

        image = Image.open(image_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        if embedding_path:
            try:
                embedding = torch.load(embedding_path, map_location='cpu', weights_only=True).squeeze()
            except FileNotFoundError:
                print(f"[Warning] Embedding file not found: {embedding_path}")
                embedding = torch.zeros(self.embedding_dim)
        else:
            embedding = torch.zeros(self.embedding_dim)

        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "embedding": embedding,
            "is_real": torch.tensor(is_real, dtype=torch.bool)
        }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Test UnclipAndRealDataset')
    parser.add_argument('--data_root', type=str, default='./data', help='Root directory of datasets')
    parser.add_argument('--dataset', type=str, default='CIFAR10', help='Dataset name')
    parser.add_argument('--num_gen', type=int, default=1, help='Number of generated images per real')
    args = parser.parse_args()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    try:
        print(f"\n--- Testing {args.dataset} Train dataset (NumGen={args.num_gen}) ---")
        train_dataset = UnclipAndRealDataset(
            root_dir=args.data_root, dataset_name=args.dataset, split='train',
            transform=transform, embedding_dim=1024,
            num_gen_images_per_real=args.num_gen
        )
        if len(train_dataset) > 0:
            train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
            for i, batch in enumerate(train_loader):
                print(f"\nTrain batch {i+1}:")
                print(f"  'image' shape: {batch['image'].shape}")
                print(f"  'label' shape: {batch['label'].shape}")
                print(f"  'embedding' shape: {batch['embedding'].shape}")
                real_count = batch['is_real'].sum().item()
                gen_count = len(batch['is_real']) - real_count
                print(f"  Real: {real_count}, Generated: {gen_count}")
                if i >= 1:
                    break
            print("\nTrain dataset OK.")

        print(f"\n--- Testing {args.dataset} Val dataset ---")
        val_dataset = UnclipAndRealDataset(
            root_dir=args.data_root, dataset_name=args.dataset, split='val',
            transform=transform, embedding_dim=1024
        )
        if len(val_dataset) > 0:
            val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)
            for i, batch in enumerate(val_loader):
                print(f"\nVal batch {i+1}:")
                print(f"  'image' shape: {batch['image'].shape}")
                print(f"  'label' shape: {batch['label'].shape}")
                print(f"  'embedding' shape: {batch['embedding'].shape}")
                is_dummy = torch.all(batch['embedding'] == 0)
                print(f"  Embedding is dummy? -> {is_dummy}")
                if i >= 1:
                    break
            print("\nVal dataset OK.")

    except Exception as e:
        print(f"\nError: {e}")
