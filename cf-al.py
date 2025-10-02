# Block 1: Counterfactual-Driven Active Learning (CF-AL) - Standalone Run
import numpy as np
import matplotlib.pyplot as plt
# skopt imports not strictly needed for standalone CF-AL run, but kept for consistency if run_active_learning is used elsewhere
# from skopt import gp_minimize
# from skopt.space import Real, Integer
# from skopt.plots import plot_convergence
import time
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import glob
from sklearn.model_selection import train_test_split
from sklearn.metrics import pairwise_distances
import copy
import random
import traceback
from scipy.stats import entropy
import cv2

# --- Configuration (Set DATASET_PATH in __main__) ---
DATASET_PATH = "" # Placeholder, set in __main__
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Utility Functions ---
def check_dataset(base_path):
    global DATASET_PATH
    DATASET_PATH = base_path

    if not DATASET_PATH or not os.path.exists(DATASET_PATH):
        print(f"Dataset root path '{DATASET_PATH}' is not set or does not exist!")
        if 'google.colab' in str(get_ipython() if hasattr(__builtins__,'get_ipython') else ''):
             print("Please mount your Google Drive first and ensure the path is correct.")
        return False

    training_path = os.path.join(DATASET_PATH, "Training")
    testing_path = os.path.join(DATASET_PATH, "Testing")

    if not os.path.exists(training_path): print(f"Training folder not found at: {training_path}"); return False
    if not os.path.exists(testing_path): print(f"Testing folder not found at: {testing_path}"); return False

    print("Dataset structure:")
    training_classes = [d for d in os.listdir(training_path) if os.path.isdir(os.path.join(training_path, d))]
    if not training_classes: print(f"No class subdirectories found in {training_path}"); return False
    print(f"Training classes: {training_classes} ({len(training_classes)})")
    for cls_name in training_classes[:min(3, len(training_classes))]:
        class_path = os.path.join(training_path, cls_name)
        num_samples = len([f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f)) and f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        print(f"  Class '{cls_name}': {num_samples} samples")
    if len(training_classes) > 3: print(f"  ... and {len(training_classes) - 3} more classes")
    return True

# --- Dataset and Model ---
class ImageDataset(Dataset):
    def __init__(self, data_dir, transform=None, max_cache_size=50):
        self.data_dir = data_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        self.cache = {}
        self.max_cache_size = max_cache_size

        if not self.data_dir or not os.path.exists(self.data_dir):
            if self.data_dir:
                 print(f"Warning: Data directory '{self.data_dir}' provided but does not exist. Dataset will be empty initially.")
            return

        classes = sorted([d for d in os.listdir(self.data_dir) if os.path.isdir(os.path.join(self.data_dir, d))])
        if not classes: print(f"Warning: No subdirectories (classes) found in {self.data_dir}"); return
        for i, cls_name in enumerate(classes):
            self.class_to_idx[cls_name] = i
            self.idx_to_class[i] = cls_name
            class_path = os.path.join(self.data_dir, cls_name)
            image_files = glob.glob(os.path.join(class_path, "*.jpg")) + \
                          glob.glob(os.path.join(class_path, "*.jpeg")) + \
                          glob.glob(os.path.join(class_path, "*.png"))
            for img_path in image_files:
                self.image_paths.append(img_path)
                self.labels.append(i)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        if not (0 <= idx < len(self.image_paths)):
             raise IndexError(f"Index {idx} out of bounds for dataset of size {len(self.image_paths)}")
        img_path, label = self.image_paths[idx], self.labels[idx]

        image = self.cache.get(img_path)
        if image is None:
            try:
                image = Image.open(img_path)
                if len(self.cache) >= self.max_cache_size and self.cache:
                    try: del self.cache[random.choice(list(self.cache.keys()))]
                    except IndexError: pass
                if len(self.cache) < self.max_cache_size: self.cache[img_path] = image.copy()
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
                return None, -1
        else:
            image = image.copy()

        if self.transform:
            try: image = self.transform(image)
            except Exception as e:
                print(f"Error transforming image {img_path}: {e}")
                return None, label
        return image, label

def create_model(num_classes):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    original_conv = model.features[0][0]
    model.features[0][0] = nn.Conv2d(1, original_conv.out_channels,
                                    kernel_size=original_conv.kernel_size,
                                    stride=original_conv.stride,
                                    padding=original_conv.padding,
                                    bias=False)
    if hasattr(original_conv, 'weight') and original_conv.weight is not None:
        model.features[0][0].weight.data = original_conv.weight.data.sum(dim=1, keepdim=True) / 3.0
    else:
        nn.init.kaiming_normal_(model.features[0][0].weight, mode='fan_out', nonlinearity='relu')

    total_blocks = len(model.features)
    freeze_ratio = 0.5
    blocks_to_freeze = int(total_blocks * freeze_ratio)
    for i, block in enumerate(model.features):
        if i < blocks_to_freeze:
            for param in block.parameters():
                param.requires_grad = False
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.classifier[1].in_features, num_classes)
    )
    return model.to(device)

# --- Counterfactual-Inspired Perturbation Methods ---
class CounterfactualInspiredPerturbations:
    @staticmethod
    def intensity_perturbation(image_tensor, intensity_factor=0.1):
        if not isinstance(image_tensor, torch.Tensor): image_tensor = torch.tensor(image_tensor).float()
        perturbed = image_tensor.clone()
        noise = torch.randn_like(perturbed) * intensity_factor
        perturbed = torch.clamp(perturbed + noise, 0, 1)
        return perturbed

    @staticmethod
    def spatial_deformation(image_tensor, max_shift=3):
        if not isinstance(image_tensor, torch.Tensor): image_tensor = torch.tensor(image_tensor).float()
        if len(image_tensor.shape) == 4: img_np = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        elif len(image_tensor.shape) == 3: img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
        else: raise ValueError("Unsupported image_tensor shape for spatial_deformation")

        shift_x = np.random.randint(-max_shift, max_shift + 1)
        shift_y = np.random.randint(-max_shift, max_shift + 1)
        shifted_img = np.roll(img_np, shift_x, axis=0)
        shifted_img = np.roll(shifted_img, shift_y, axis=1)
        shifted_tensor = torch.from_numpy(shifted_img).permute(2,0,1).float()
        if len(image_tensor.shape) == 4: shifted_tensor = shifted_tensor.unsqueeze(0)
        return shifted_tensor.to(image_tensor.device)

    @staticmethod
    def texture_modification(image_tensor, blur_kernel_size=3, blur_strength=1.0):
        if not isinstance(image_tensor, torch.Tensor): image_tensor = torch.tensor(image_tensor).float()
        if len(image_tensor.shape) == 4: img_for_cv = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        elif len(image_tensor.shape) == 3: img_for_cv = image_tensor.permute(1, 2, 0).cpu().numpy()
        else: raise ValueError("Unsupported image_tensor shape for texture_modification")

        if img_for_cv.max() <= 1.0 + 1e-6 : img_for_cv_uint8 = (img_for_cv * 255).astype(np.uint8)
        else: img_for_cv_uint8 = img_for_cv.astype(np.uint8)

        k_size = blur_kernel_size if blur_kernel_size % 2 == 1 else blur_kernel_size + 1
        if img_for_cv_uint8.shape[2] == 1:
            blurred_cv = cv2.GaussianBlur(img_for_cv_uint8[:,:,0], (k_size, k_size), blur_strength)
            blurred_cv = np.expand_dims(blurred_cv, axis=2)
        else:
            blurred_cv = cv2.GaussianBlur(img_for_cv_uint8, (k_size, k_size), blur_strength)

        blurred_float = blurred_cv.astype(np.float32) / 255.0
        if len(blurred_float.shape) == 2: blurred_float = np.expand_dims(blurred_float, axis=2)
        blurred_tensor = torch.from_numpy(blurred_float).permute(2,0,1).float()
        if len(image_tensor.shape) == 4: blurred_tensor = blurred_tensor.unsqueeze(0)
        return blurred_tensor.to(image_tensor.device)

    @staticmethod
    def anatomical_masking(image_tensor, mask_ratio=0.05):
        if not isinstance(image_tensor, torch.Tensor): image_tensor = torch.tensor(image_tensor).float()
        masked = image_tensor.clone()
        if len(masked.shape) == 4: C, H, W = masked.shape[1], masked.shape[2], masked.shape[3]; img_to_mask = masked[0]
        elif len(masked.shape) == 3: C, H, W = masked.shape[0], masked.shape[1], masked.shape[2]; img_to_mask = masked
        else: raise ValueError("Unsupported image_tensor shape for anatomical_masking")

        margin = int(min(H,W) * mask_ratio * 1.5); margin = max(margin, 1)
        center_x = np.random.randint(margin, W - margin) if W > 2 * margin else W // 2
        center_y = np.random.randint(margin, H - margin) if H > 2 * margin else H // 2
        radius = int(min(H, W) * mask_ratio); radius = max(radius, 1)
        y_coords, x_coords = np.ogrid[:H, :W]
        mask_np = (x_coords - center_x)**2 + (y_coords - center_y)**2 <= radius**2
        mask_value = torch.mean(img_to_mask)
        for c_idx in range(C): img_to_mask[c_idx, mask_np] = mask_value
        return masked

# --- Counterfactual-Driven Active Learning Strategy ---
class CounterfactualActiveLearning:
    REASONING_STABILITY_WEIGHTS = {
        'prediction_variance': 0.2, 'confidence_variance': 0.2,
        'boundary_crossings': 0.3, 'medical_consistency': 0.3
    }
    NUM_CF_PER_METHOD = 4
    PERTURBATION_STRENGTHS = {
        'intensity_factor': 0.08, 'max_shift': 3,
        'blur_kernel_size': 5, 'blur_strength': 0.8, 'mask_ratio': 0.08
    }

    def __init__(self, model, labeled_dataset, unlabeled_dataset, val_dataset, test_dataset,
                 device, base_train_transform, eval_transform, perturbation_strengths=None):
        self.model = model
        self.labeled_dataset = labeled_dataset
        self.unlabeled_dataset = unlabeled_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.device = device
        self.base_train_transform = base_train_transform
        self.eval_transform = eval_transform
        if self.base_train_transform and self.labeled_dataset:
            self.labeled_dataset.transform = self.base_train_transform
        self.model.most_recent_epoch_losses = []
        self.perturb_strengths = perturbation_strengths if perturbation_strengths else self.PERTURBATION_STRENGTHS
        self.cf_perturb_generators = {
            'intensity': lambda t: CounterfactualInspiredPerturbations.intensity_perturbation(t, intensity_factor=self.perturb_strengths['intensity_factor']),
            'spatial': lambda t: CounterfactualInspiredPerturbations.spatial_deformation(t, max_shift=self.perturb_strengths['max_shift']),
            'texture': lambda t: CounterfactualInspiredPerturbations.texture_modification(t, blur_kernel_size=self.perturb_strengths['blur_kernel_size'], blur_strength=self.perturb_strengths['blur_strength']),
            'anatomical': lambda t: CounterfactualInspiredPerturbations.anatomical_masking(t, mask_ratio=self.perturb_strengths['mask_ratio'])
        }
        self.num_cf_per_method = CounterfactualActiveLearning.NUM_CF_PER_METHOD

    def generate_perturbations(self, image_tensor_cpu):
        perturbations = {}
        for method_name, generator_func in self.cf_perturb_generators.items():
            try:
                pert_list = [generator_func(image_tensor_cpu.to(self.device)).cpu() for _ in range(self.num_cf_per_method) if generator_func(image_tensor_cpu.to(self.device)) is not None]
                perturbations[method_name] = pert_list
            except Exception as e:
                print(f"Warning: Perturbation generator {method_name} failed: {e}")
                perturbations[method_name] = []
        return perturbations

    def reasoning_stability_score(self, sample_idx_in_unlabeled):
        try:
            img_path = self.unlabeled_dataset.image_paths[sample_idx_in_unlabeled]
            pil_image = Image.open(img_path)
            image_tensor_cpu = self.eval_transform(pil_image)
        except Exception as e:
            print(f"Error loading sample {sample_idx_in_unlabeled} for stability scoring: {e}")
            return 0.0

        perturbed_samples_dict = self.generate_perturbations(image_tensor_cpu)
        all_perturbed_tensors = [p for pert_list in perturbed_samples_dict.values() for p in pert_list]
        if not all_perturbed_tensors: return 0.0

        self.model.eval()
        with torch.no_grad():
            original_output = self.model(image_tensor_cpu.unsqueeze(0).to(self.device))
            original_prob_np = torch.softmax(original_output, dim=1)[0].cpu().numpy()

        all_probs_np = [original_prob_np]
        confidences = [np.max(original_prob_np)]
        batch_size = 16
        for i in range(0, len(all_perturbed_tensors), batch_size):
            batch_tensors = all_perturbed_tensors[i:i+batch_size]
            try:
                batch = torch.stack([tensor for tensor in batch_tensors])
                with torch.no_grad():
                    batch_outputs = self.model(batch.to(self.device))
                    batch_probs_gpu = torch.softmax(batch_outputs, dim=1)
                    for prob_gpu in batch_probs_gpu:
                        prob_np = prob_gpu.cpu().numpy()
                        all_probs_np.append(prob_np)
                        confidences.append(np.max(prob_np))
            except Exception as e:
                print(f"Error in batch prediction (stability score): {e}")
                for pert_tensor_cpu in batch_tensors: # Fallback
                    try:
                        with torch.no_grad():
                            pert_output = self.model(pert_tensor_cpu.unsqueeze(0).to(self.device))
                            pert_prob_gpu = torch.softmax(pert_output, dim=1)[0]
                            pert_prob_np = pert_prob_gpu.cpu().numpy()
                            all_probs_np.append(pert_prob_np)
                            confidences.append(np.max(pert_prob_np))
                    except Exception as e_ind: print(f"Error in individual perturbed sample prediction: {e_ind}")

        if len(all_probs_np) < 2: return 0.0
        pred_matrix_np = np.array(all_probs_np)

        raw_pred_variance = np.mean(np.var(pred_matrix_np, axis=0))
        score_pred_variance = np.clip(raw_pred_variance / 0.1, 0, 1)
        raw_conf_variance = np.var(confidences)
        score_conf_variance = np.clip(raw_conf_variance / 0.1, 0, 1)
        original_class = np.argmax(original_prob_np)
        perturbed_classes = np.argmax(pred_matrix_np[1:], axis=1)
        crossings = np.sum(perturbed_classes != original_class)
        score_boundary_crossings = crossings / len(perturbed_classes) if len(perturbed_classes) > 0 else 0.0
        kl_divergences = [entropy(original_prob_np + 1e-9, p + 1e-9) for p in pred_matrix_np[1:]]
        raw_medical_consistency = np.std(kl_divergences) if kl_divergences else 0.0
        num_classes = original_prob_np.shape[0]
        max_expected_kl_std = np.log(num_classes) / 2 if num_classes > 1 else 1.0
        score_medical_consistency = np.clip(raw_medical_consistency / max_expected_kl_std, 0, 1) if max_expected_kl_std > 0 else 0.0

        w = self.REASONING_STABILITY_WEIGHTS
        instability_score = (w['prediction_variance'] * score_pred_variance +
                             w['confidence_variance'] * score_conf_variance +
                             w['boundary_crossings'] * score_boundary_crossings +
                             w['medical_consistency'] * score_medical_consistency)
        return np.clip(instability_score, 0.0, 1.0)

    def _get_features(self, image_tensor_batch_device):
        self.model.eval()
        features_out = {}
        def hook_fn(module, input, output): features_out['features'] = output.detach()
        hook_handle = self.model.features.register_forward_hook(hook_fn)
        with torch.no_grad(): _ = self.model(image_tensor_batch_device)
        hook_handle.remove()
        if 'features' not in features_out:
            print("Warning: Feature extraction hook failed.")
            num_feat = self.model.classifier.in_features if hasattr(self.model.classifier, 'in_features') else self.model.classifier[1].in_features # Adjust based on actual classifier
            return torch.zeros((image_tensor_batch_device.size(0), num_feat)).cpu().numpy()
        features = features_out['features']
        pooled_features = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
        return pooled_features.view(pooled_features.size(0), -1).cpu().numpy()

    def diversity_aware_selection(self, k_pool_size, m_to_select, alpha=0.5):
        if not self.unlabeled_dataset or len(self.unlabeled_dataset) == 0: return np.array([]), np.array([])
        num_unlabeled = min(len(self.unlabeled_dataset), 2000)
        actual_m_to_select = min(m_to_select, num_unlabeled)
        if actual_m_to_select == 0: return np.array([]), np.array([])
        actual_k_pool_size = min(k_pool_size, num_unlabeled); actual_k_pool_size = max(actual_k_pool_size, actual_m_to_select)

        print("Calculating instability scores for diversity-aware selection...")
        instability_scores_all = np.zeros(num_unlabeled)
        batch_size_instab = 8
        for i in range(0, num_unlabeled, batch_size_instab):
            batch_indices = list(range(i, min(i+batch_size_instab, num_unlabeled)))
            batch_scores = [self.reasoning_stability_score(idx) for idx in batch_indices]
            instability_scores_all[batch_indices] = batch_scores
            if i % (batch_size_instab * 5) == 0: print(f"  Processed {i}/{num_unlabeled} for instability...")

        if np.all(instability_scores_all < 1e-6):
            print("Warning: All instability scores are near zero. Selecting randomly.")
            random_indices = np.random.choice(num_unlabeled, actual_m_to_select, replace=False)
            return random_indices, instability_scores_all[random_indices]

        top_k_global_indices = np.argsort(instability_scores_all)[-actual_k_pool_size:] if num_unlabeled > actual_k_pool_size else np.arange(num_unlabeled)
        instability_scores_k_pool = instability_scores_all[top_k_global_indices]

        top_k_pil_images, valid_top_k_indices_for_features = [], []
        for idx in top_k_global_indices:
            try:
                pil_img = Image.open(self.unlabeled_dataset.image_paths[idx]) #.convert('RGB') # Convert handled by transform
                top_k_pil_images.append(pil_img)
                valid_top_k_indices_for_features.append(idx)
            except Exception as e: print(f"Error loading image for feature extraction: {e}")
        if not top_k_pil_images:
            print("Warning: No images for k-pool feature extraction. Selecting by instability only.")
            return top_k_global_indices[:actual_m_to_select], instability_scores_k_pool[:actual_m_to_select]

        top_k_global_indices = np.array(valid_top_k_indices_for_features)
        instability_scores_k_pool = instability_scores_all[top_k_global_indices]


        img_tensors_for_grad = []
        for img in top_k_pil_images:
            try: img_tensors_for_grad.append(self.eval_transform(img))
            except Exception as e: print(f"Error transforming for grad: {e}"); img_tensors_for_grad.append(None)

        valid_grad_indices = [i for i, t in enumerate(img_tensors_for_grad) if t is not None]
        valid_grad_tensors = [img_tensors_for_grad[i] for i in valid_grad_indices]
        gradient_magnitudes_k_pool = np.zeros(len(img_tensors_for_grad))

        if valid_grad_tensors:
            self.model.eval()
            grad_batch_size = 16
            computed_grads_list = []
            for i in range(0, len(valid_grad_tensors), grad_batch_size):
                batch_g = valid_grad_tensors[i:i+grad_batch_size]
                batch_g_tensor = torch.stack(batch_g).to(self.device)
                batch_g_tensor.requires_grad_(True)
                output_g = self.model(batch_g_tensor)
                pred_g = torch.softmax(output_g, dim=1)
                confidence_g, _ = torch.max(pred_g, 1)
                self.model.zero_grad()
                confidence_g.backward(torch.ones_like(confidence_g))
                grad_mags_g = torch.norm(batch_g_tensor.grad, p=2, dim=(1,2,3)).cpu().numpy()
                computed_grads_list.extend(grad_mags_g)

            for original_idx, grad_val in zip(valid_grad_indices, computed_grads_list):
                 gradient_magnitudes_k_pool[original_idx] = grad_val


        class TempImageHolderDataset(Dataset):
            def __init__(self, pil_list, transform): self.pil_list, self.transform = pil_list, transform
            def __len__(self): return len(self.pil_list)
            def __getitem__(self, i): img = self.pil_list[i]; return self.transform(img) if self.transform else img

        feature_dataset = TempImageHolderDataset(top_k_pil_images, self.eval_transform)
        feature_loader = DataLoader(feature_dataset, batch_size=min(32, len(feature_dataset)), shuffle=False, num_workers=0)
        k_pool_features_list = [self._get_features(b.to(self.device)) for b in feature_loader if b is not None and len(b) > 0]

        if not k_pool_features_list:
            print("Warning: k-pool feature extraction failed. Selecting by instability only.")
            return top_k_global_indices[:actual_m_to_select], instability_scores_k_pool[:actual_m_to_select]
        k_pool_features = np.concatenate(k_pool_features_list, axis=0)

        if k_pool_features.shape[0] != len(top_k_global_indices):
            print(f"Warning: Mismatch k_pool_features ({k_pool_features.shape[0]}) and top_k ({len(top_k_global_indices)}). Fallback.")
            num_to_sel = min(actual_m_to_select, len(top_k_global_indices))
            return top_k_global_indices[:num_to_sel], instability_scores_k_pool[:num_to_sel]

        min_i, max_i = np.min(instability_scores_k_pool), np.max(instability_scores_k_pool)
        norm_inst_k = (instability_scores_k_pool - min_i) / (max_i - min_i) if max_i - min_i > 1e-6 else np.ones_like(instability_scores_k_pool) * 0.5

        norm_grad_mag_k = None
        if len(gradient_magnitudes_k_pool) == len(top_k_global_indices) and np.any(gradient_magnitudes_k_pool > 1e-6): # Check if any non-zero
            min_g, max_g = np.min(gradient_magnitudes_k_pool), np.max(gradient_magnitudes_k_pool)
            if max_g - min_g > 1e-6:
                norm_grad_mag_k = (gradient_magnitudes_k_pool - min_g) / (max_g - min_g)
            else: # All same non-zero value
                norm_grad_mag_k = np.ones_like(gradient_magnitudes_k_pool) * 0.5
        else: # All zeros or not computed properly
            norm_grad_mag_k = np.zeros_like(gradient_magnitudes_k_pool) # Effectively gives 0 weight if all are zero

        selected_indices_in_k_pool = []
        if len(norm_inst_k) == 0: return np.array([]), np.array([])

        # Initial selection based on max combined score (instability + gradient)
        if norm_grad_mag_k is not None:
            combined_initial_score = 0.7 * norm_inst_k + 0.3 * norm_grad_mag_k # Example weighting
        else:
            combined_initial_score = norm_inst_k

        first_idx_in_k_pool = np.argmax(combined_initial_score)
        selected_indices_in_k_pool.append(first_idx_in_k_pool)
        num_sel_pool = 1

        for _ in range(1, min(actual_m_to_select, len(k_pool_features))):
            if num_sel_pool >= len(k_pool_features): break
            cand_scores, cand_k_indices = [], []
            curr_sel_feats = k_pool_features[selected_indices_in_k_pool]
            for i_k in range(len(k_pool_features)):
                if i_k in selected_indices_in_k_pool: continue
                dist = pairwise_distances(k_pool_features[i_k].reshape(1, -1), curr_sel_feats)
                div_score = np.min(dist) if dist.size > 0 else 0.0
                cand_scores.append(div_score); cand_k_indices.append(i_k)

            if not cand_scores: break
            div_scores_np = np.array(cand_scores)
            min_d, max_d = np.min(div_scores_np), np.max(div_scores_np)
            norm_div_cand = (div_scores_np - min_d)/(max_d - min_d) if max_d - min_d > 1e-6 else np.ones_like(div_scores_np)*0.5

            inst_cand = norm_inst_k[cand_k_indices]

            if norm_grad_mag_k is not None:
                grad_cand = norm_grad_mag_k[cand_k_indices]
                # Adjusted alpha for 3-way weighting: instability, diversity, gradient
                w_inst = alpha * 0.6  # e.g. 60% of alpha for instability
                w_div = (1.0-alpha) * 0.6 # e.g. 60% of (1-alpha) for diversity
                w_grad = 0.4 # Remaining 40% for gradient
                final_scores_cand = w_inst * inst_cand + w_div * norm_div_cand + w_grad * grad_cand
            else:
                final_scores_cand = alpha * inst_cand + (1.0-alpha) * norm_div_cand

            best_cand_rel_idx = np.argmax(final_scores_cand)
            best_idx_in_k = cand_k_indices[best_cand_rel_idx]
            selected_indices_in_k_pool.append(best_idx_in_k); num_sel_pool +=1

        final_sel_global_indices = top_k_global_indices[selected_indices_in_k_pool]
        final_sel_inst_scores = instability_scores_all[final_sel_global_indices]
        return final_sel_global_indices, final_sel_inst_scores

    def select_samples(self, k_pool_size, m_to_select, alpha):
        return self.diversity_aware_selection(k_pool_size, m_to_select, alpha=alpha)

    def update_datasets(self, selected_indices_global):
        if not isinstance(selected_indices_global, np.ndarray) or selected_indices_global.size == 0: return
        valid_indices = selected_indices_global.astype(int)
        max_idx = len(self.unlabeled_dataset.image_paths) - 1
        valid_indices = valid_indices[(valid_indices >= 0) & (valid_indices <= max_idx)]
        if valid_indices.size == 0: return

        new_paths, new_labels = [], []
        # Sort descending to pop correctly
        for global_idx in np.sort(valid_indices)[::-1]:
            try:
                new_paths.append(self.unlabeled_dataset.image_paths.pop(global_idx))
                new_labels.append(self.unlabeled_dataset.labels.pop(global_idx))
            except IndexError: continue

        self.labeled_dataset.image_paths.extend(new_paths[::-1]) # Reverse to maintain original relative order
        self.labeled_dataset.labels.extend(new_labels[::-1])

        if not self.labeled_dataset.class_to_idx and self.unlabeled_dataset.class_to_idx:
            self.labeled_dataset.class_to_idx = self.unlabeled_dataset.class_to_idx
            self.labeled_dataset.idx_to_class = self.unlabeled_dataset.idx_to_class
        elif not self.labeled_dataset.class_to_idx and hasattr(self.test_dataset, 'class_to_idx') and self.test_dataset.class_to_idx:
             self.labeled_dataset.class_to_idx = self.test_dataset.class_to_idx # Fallback to test_dataset
             self.labeled_dataset.idx_to_class = self.test_dataset.idx_to_class


    def train_model(self, epochs=10, batch_size=32, lr=0.001, use_scheduler=True):
        self.model.most_recent_epoch_losses = []
        if not self.labeled_dataset or len(self.labeled_dataset) == 0:
            print("Training skipped: Labeled dataset is empty.")
            return 0.0
        if self.base_train_transform and self.labeled_dataset.transform != self.base_train_transform:
            self.labeled_dataset.transform = self.base_train_transform

        def collate_fn_skip_none(batch):
            batch = [b for b in batch if b is not None and b[0] is not None]
            return torch.utils.data.dataloader.default_collate(batch) if batch else (None, None)

        labeled_loader = DataLoader(self.labeled_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=2, pin_memory=torch.cuda.is_available(), collate_fn=collate_fn_skip_none)
        val_loader = None
        if self.val_dataset and len(self.val_dataset) > 0:
            if self.val_dataset.transform != self.eval_transform: self.val_dataset.transform = self.eval_transform
            val_loader = DataLoader(self.val_dataset, batch_size=batch_size, shuffle=False,
                                   num_workers=2, pin_memory=torch.cuda.is_available(), collate_fn=collate_fn_skip_none)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr, weight_decay=0.01)

        scheduler, scheduler_step_on_epoch = None, False
        if use_scheduler:
            if val_loader:
                scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=max(1, epochs//3), T_mult=1, eta_min=lr/10)
                scheduler_step_on_epoch = True
            else: # Reduce on train loss if no val
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.2, verbose=False) # verbose=False for less output
                scheduler_step_on_epoch = False


        best_model_state, best_val_acc = None, 0.0
        patience, patience_counter = 5, 0
        current_best_metric = 0.0 if val_loader else float('inf') # Acc for val, loss for train-only
        best_val_loss_for_scheduler = float('inf')


        for epoch in range(epochs):
            self.model.train()
            train_loss_sum, batches_processed = 0.0, 0
            for images, labels in labeled_loader:
                if images is None or labels is None: continue
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad(); outputs = self.model(images); loss = criterion(outputs, labels)
                loss.backward(); optimizer.step(); train_loss_sum += loss.item(); batches_processed += 1
            avg_train_loss = train_loss_sum / batches_processed if batches_processed > 0 else float('inf')
            self.model.most_recent_epoch_losses.append(avg_train_loss)

            epoch_val_acc, epoch_val_loss = 0.0, float('inf')
            if val_loader:
                self.model.eval()
                val_correct, val_total, val_loss_sum, val_batches = 0,0,0.0,0
                with torch.no_grad():
                    for images_v, labels_v in val_loader:
                        if images_v is None or labels_v is None: continue
                        images_v, labels_v = images_v.to(self.device), labels_v.to(self.device)
                        outputs_v = self.model(images_v); val_loss = criterion(outputs_v, labels_v).item()
                        val_loss_sum += val_loss; val_batches += 1
                        _, pred_v = torch.max(outputs_v.data, 1); val_total += labels_v.size(0)
                        val_correct += (pred_v == labels_v).sum().item()
                epoch_val_acc = val_correct / val_total if val_total > 0 else 0.0
                epoch_val_loss = val_loss_sum / val_batches if val_batches > 0 else float('inf')
                print(f' E{epoch+1}/{epochs}, TrL:{avg_train_loss:.4f}, VaL:{epoch_val_loss:.4f}, VaAcc:{epoch_val_acc:.4f}', end='')

                improved = epoch_val_acc > current_best_metric or (epoch_val_acc == current_best_metric and epoch_val_loss < best_val_loss_for_scheduler * 0.99)
                if improved:
                    current_best_metric = epoch_val_acc
                    best_val_loss_for_scheduler = epoch_val_loss # Update best loss for scheduler step
                    best_model_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0; print(" (*)")
                else:
                    patience_counter +=1; print(f" (p={patience_counter})")

            else: # No validation
                print(f' E{epoch+1}/{epochs}, TrL:{avg_train_loss:.4f}, VaAcc: N/A', end='')
                if avg_train_loss < current_best_metric:
                    current_best_metric = avg_train_loss
                    best_model_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0; print(" (*)")
                else:
                    patience_counter +=1; print(f" (p={patience_counter})")

            if patience_counter >= patience: print(f" Early stopping."); break

            if scheduler:
                if scheduler_step_on_epoch: scheduler.step()
                elif isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    metric_for_scheduler = epoch_val_loss if val_loader else avg_train_loss
                    scheduler.step(metric_for_scheduler)

        if best_model_state: self.model.load_state_dict(best_model_state); print("Loaded best model.")
        return current_best_metric if val_loader else 0.0 # Return best val_acc or 0 if no val


    def evaluate_model(self, dataset_to_eval=None):
        eval_name = "Test"
        if dataset_to_eval is None: dataset_to_eval = self.test_dataset
        elif dataset_to_eval == self.val_dataset: eval_name = "Validation"
        else: eval_name = "Custom"

        if not dataset_to_eval or len(dataset_to_eval) == 0:
            print(f"Eval: {eval_name} dataset is empty."); return 0.0

        original_transform = dataset_to_eval.transform
        if dataset_to_eval.transform != self.eval_transform: dataset_to_eval.transform = self.eval_transform

        def collate_fn_skip_none(batch):
            batch = [b for b in batch if b is not None and b[0] is not None]
            return torch.utils.data.dataloader.default_collate(batch) if batch else (None, None)

        loader = DataLoader(dataset_to_eval, batch_size=32, shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available(), collate_fn=collate_fn_skip_none)
        self.model.eval(); correct, total = 0,0
        with torch.no_grad():
            for images, labels in loader:
                if images is None or labels is None: continue
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images); _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0); correct += (predicted == labels).sum().item()
        if dataset_to_eval.transform != original_transform: dataset_to_eval.transform = original_transform
        acc = correct/total if total > 0 else 0.0
        print(f'{eval_name} Accuracy: {acc:.4f} ({correct}/{total})')
        return acc

# --- Active Learning Simulation ---
def run_active_learning_cf_al(k_pool_size_param, alpha_param, data_path_root,
                           num_initial=100, num_queries=5, query_size=20,
                           random_seed_base=42,
                           perturbation_strengths_override=None, use_scheduler_in_train=False):
    current_run_seed = random_seed_base # Using base seed directly for simplicity in single run
    print(f"Running CF-AL: k_pool={k_pool_size_param}, alpha={alpha_param:.3f}, seed={current_run_seed}")
    random.seed(current_run_seed); np.random.seed(current_run_seed); torch.manual_seed(current_run_seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(current_run_seed)

    history = {'num_labeled_samples': [], 'val_accuracy': [], 'test_accuracy': [],
               'avg_train_loss_per_epoch': [], 'selected_sample_scores': [], 'instability_analysis': []}

    base_train_transform = transforms.Compose([
        transforms.Resize((256, 256)), transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.Grayscale(num_output_channels=1), transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])])
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])])

    training_path = os.path.join(data_path_root, "Training")
    testing_path = os.path.join(data_path_root, "Testing")
    if not os.path.exists(training_path) or not os.path.exists(testing_path):
        raise FileNotFoundError(f"Training/Testing folder not found in {data_path_root}.")

    full_train_img_dataset = ImageDataset(training_path, transform=None)
    test_img_dataset = ImageDataset(testing_path, transform=eval_transform)
    if len(full_train_img_dataset) == 0: print("Error: Full training dataset empty."); return 0.0, history

    num_classes = len(full_train_img_dataset.class_to_idx) if full_train_img_dataset.class_to_idx else \
                  len(np.unique([l for l in full_train_img_dataset.labels if l != -1]))
    if num_classes == 0: print("Error: Num classes is 0."); return 0.0, history
    model = create_model(num_classes)

    actual_num_initial = min(num_initial, len(full_train_img_dataset))
    actual_num_initial = max(actual_num_initial, num_classes * 2) # Ensure at least 2 per class
    actual_num_initial = min(actual_num_initial, len(full_train_img_dataset))
    if actual_num_initial == 0 or actual_num_initial < num_classes:
        print(f"Error: Too few initial samples ({actual_num_initial}) for {num_classes} classes."); return 0.0, history

    valid_labels_for_split = [l for l in full_train_img_dataset.labels if l != -1]
    valid_indices_for_split = [i for i,l in enumerate(full_train_img_dataset.labels) if l != -1]
    if len(valid_indices_for_split) < actual_num_initial:
        print(f"Warning: Not enough valid samples for initial pool. Using {len(valid_indices_for_split)}.")
        actual_num_initial = len(valid_indices_for_split)
        if actual_num_initial < num_classes: print("Error: Not enough valid for one per class."); return 0.0, history

    try:
        initial_labeled_indices_rel, _ = train_test_split( # Use _ for unlabeled part from this split
            list(range(len(valid_indices_for_split))),
            train_size=actual_num_initial, # Specify train_size
            random_state=current_run_seed,
            stratify=[valid_labels_for_split[i] for i in range(len(valid_indices_for_split))]
        )
        initial_labeled_indices = [valid_indices_for_split[i] for i in initial_labeled_indices_rel]
        unlabeled_indices = list(set(valid_indices_for_split) - set(initial_labeled_indices))
    except ValueError as e:
        print(f"Warning: Stratified split failed ({e}). Using random split.")
        initial_labeled_indices = random.sample(valid_indices_for_split, actual_num_initial)
        unlabeled_indices = list(set(valid_indices_for_split) - set(initial_labeled_indices))

    labeled_dataset = ImageDataset(data_dir=None, transform=base_train_transform)
    unlabeled_dataset = ImageDataset(data_dir=None, transform=None) # Transform applied during selection
    for dset, indices_list in [(labeled_dataset, initial_labeled_indices), (unlabeled_dataset, unlabeled_indices)]:
        dset.image_paths = [full_train_img_dataset.image_paths[i] for i in indices_list]
        dset.labels = [full_train_img_dataset.labels[i] for i in indices_list]
        dset.class_to_idx = full_train_img_dataset.class_to_idx
        dset.idx_to_class = full_train_img_dataset.idx_to_class

    val_dataset = None
    MIN_TRAIN_SAMPLES_AFTER_VAL = num_classes * 2
    if len(labeled_dataset) > num_classes * (MIN_TRAIN_SAMPLES_AFTER_VAL + 1): # e.g. > 4 * 3 = 12 for 4 classes
        val_share = 0.2
        max_val_s = len(labeled_dataset) - MIN_TRAIN_SAMPLES_AFTER_VAL
        val_s = int(val_share * len(labeled_dataset))
        val_s = min(val_s, max_val_s); val_s = max(val_s, num_classes)

        if val_s > 0 and (len(labeled_dataset) - val_s) >= MIN_TRAIN_SAMPLES_AFTER_VAL:
            try:
                temp_indices = list(range(len(labeled_dataset)))
                train_sub_idx, val_sub_idx = train_test_split(temp_indices, test_size=val_s, random_state=current_run_seed, stratify=labeled_dataset.labels)

                val_dataset = ImageDataset(data_dir=None, transform=eval_transform)
                val_dataset.image_paths = [labeled_dataset.image_paths[i] for i in val_sub_idx]
                val_dataset.labels = [labeled_dataset.labels[i] for i in val_sub_idx]
                val_dataset.class_to_idx = labeled_dataset.class_to_idx
                val_dataset.idx_to_class = labeled_dataset.idx_to_class

                labeled_dataset.image_paths = [labeled_dataset.image_paths[i] for i in train_sub_idx]
                labeled_dataset.labels = [labeled_dataset.labels[i] for i in train_sub_idx]
                if len(val_dataset) < num_classes: print(f"Warning: Val set has {len(val_dataset)} samples < num_classes ({num_classes}).")
            except ValueError as e: print(f"Warning: Val split failed ({e}). No val set."); val_dataset = None
        else: print("Not enough for val split. No val set."); val_dataset = None
    else: print("Initial labeled too small for val split. No val set."); val_dataset = None

    cf_al = CounterfactualActiveLearning(model, labeled_dataset, unlabeled_dataset, val_dataset, test_img_dataset, device,
                                         base_train_transform, eval_transform, perturbation_strengths_override)
    print(f"Initial: {len(labeled_dataset)} L, {len(unlabeled_dataset)} U, {len(val_dataset) if val_dataset else 0} V, {len(test_img_dataset)} T.")

    for query_round in range(num_queries + 1): # +1 for initial train & final eval
        print(f"\n=== Query Round {query_round + 1}/{num_queries +1} (CF-AL) ===")
        epochs_curr = 15 if query_round < num_queries else 25
        lr_curr = 0.0005 if query_round < num_queries else 0.0001
        val_acc = cf_al.train_model(epochs=epochs_curr, batch_size=16, lr=lr_curr, use_scheduler=use_scheduler_in_train)
        test_acc = cf_al.evaluate_model()

        history['num_labeled_samples'].append(len(cf_al.labeled_dataset))
        history['val_accuracy'].append(val_acc if val_dataset else 0.0)
        history['test_accuracy'].append(test_acc)
        avg_loss = np.mean(cf_al.model.most_recent_epoch_losses) if cf_al.model.most_recent_epoch_losses else 0.0
        history['avg_train_loss_per_epoch'].append(avg_loss)
        print(f"Round {query_round+1} Perf - ValAcc:{val_acc:.4f}, TestAcc:{test_acc:.4f}, AvgTrLoss:{avg_loss:.4f}")

        if query_round == num_queries: break
        if len(cf_al.unlabeled_dataset) > 0:
            actual_qs = min(query_size, len(cf_al.unlabeled_dataset))
            if actual_qs == 0: break
            sel_indices, sel_scores = cf_al.select_samples(
                k_pool_size=min(int(k_pool_size_param), len(cf_al.unlabeled_dataset)),
                m_to_select=actual_qs, alpha=alpha_param)

            instab_anal = {}
            if sel_scores is not None and len(sel_scores) > 0:
                instab_anal = {'mean_instability': float(np.mean(sel_scores)), 'std_instability': float(np.std(sel_scores)),
                               'max_instability': float(np.max(sel_scores)), 'min_instability': float(np.min(sel_scores)),
                               'samples_selected': len(sel_indices) if sel_indices is not None else 0}
                print(f"  Instab Analysis: Mean={instab_anal['mean_instability']:.3f}, Std={instab_anal['std_instability']:.3f}")
            else: instab_anal = {'samples_selected': len(sel_indices) if sel_indices is not None else 0}
            history['selected_sample_scores'].append(sel_scores.tolist() if sel_scores is not None else [])
            history['instability_analysis'].append(instab_anal)

            if sel_indices is not None and len(sel_indices) > 0:
                print(f"Adding {len(sel_indices)} samples.")
                cf_al.update_datasets(sel_indices)
            else: print("No samples selected. Stopping."); break
        else: print("No unlabeled data left."); history['selected_sample_scores'].append([]); history['instability_analysis'].append({}); break

    final_test_acc = history['test_accuracy'][-1] if history['test_accuracy'] else 0.0
    print(f"\nCF-AL Final - TestAcc: {final_test_acc:.4f}, Total Labeled: {len(cf_al.labeled_dataset)}")
    return final_test_acc, history

if __name__ == "__main__":
    print("--- Block 1: Counterfactual-Driven Active Learning (CF-AL) ---")
    print(f"Using device: {device}")

    # !!! IMPORTANT: Set your DATASET_PATH here !!!
    # Example: dataset_base_path = "/content/drive/MyDrive/dataset"
    # Example: dataset_base_path = "path/to/your/local/dataset"
    dataset_base_path = "/content/drive/MyDrive/dataset" # CHANGE THIS

    if not check_dataset(dataset_base_path):
        print("Dataset check failed for CF-AL. Exiting block.")
    else:
        print("\n--- Running CF-AL with Optimized Parameters (Example) ---")
        # These are example parameters, you might get different ones from optimization
        optimized_strengths_example = {
            'intensity_factor': 0.08, 'max_shift': 3,
            'blur_kernel_size': 5, 'blur_strength': 0.8, 'mask_ratio': 0.08
        }

        final_accuracy_cf_al, detailed_history_cf_al = run_active_learning_cf_al(
            k_pool_size_param=150, alpha_param=0.6,
            data_path_root=DATASET_PATH,
            num_initial=50, num_queries=5, query_size=10, # Reduced for quicker run
            random_seed_base=42,
            perturbation_strengths_override=optimized_strengths_example,
            use_scheduler_in_train=True
        )
        print(f"\nCF-AL Run Results: Final Test Accuracy: {final_accuracy_cf_al:.4f}")

        if detailed_history_cf_al:
            plt.figure(figsize=(18, 6))
            plt.suptitle("CF-AL Standalone Run Results", fontsize=16)

            plt.subplot(1, 3, 1) # Learning Curve
            if detailed_history_cf_al.get('num_labeled_samples') and detailed_history_cf_al.get('test_accuracy'):
                plt.plot(detailed_history_cf_al['num_labeled_samples'], detailed_history_cf_al['test_accuracy'], 'bo-', label='Test Accuracy')
            if detailed_history_cf_al.get('num_labeled_samples') and detailed_history_cf_al.get('val_accuracy') and any(detailed_history_cf_al['val_accuracy']):
                 plt.plot(detailed_history_cf_al['num_labeled_samples'], detailed_history_cf_al['val_accuracy'], 'ro-', label='Validation Accuracy')
            plt.xlabel('Number of Labeled Samples'); plt.ylabel('Accuracy');
            plt.title('Learning Curve'); plt.legend(); plt.grid(True);

            plt.subplot(1, 3, 2) # Training Loss
            if detailed_history_cf_al.get('avg_train_loss_per_epoch'):
                # Each element is an avg loss for a training session (after a query round)
                query_rounds_for_loss = range(1, len(detailed_history_cf_al['avg_train_loss_per_epoch']) + 1)
                plt.plot(query_rounds_for_loss, detailed_history_cf_al['avg_train_loss_per_epoch'], 'go-')
                plt.xlabel('Query Round'); plt.ylabel('Average Training Loss');
                plt.title('Training Loss Over Queries'); plt.grid(True); plt.xticks(query_rounds_for_loss)


            plt.subplot(1, 3, 3) # Instability Scores
            all_scores = [s for round_scores in detailed_history_cf_al.get('selected_sample_scores', []) for s in round_scores if s is not None]
            if all_scores:
                plt.hist(all_scores, bins=20, alpha=0.75, color='purple', edgecolor='black')
                plt.xlabel('Instability Score'); plt.ylabel('Frequency');
                plt.title('Instability Scores of Selected Samples'); plt.grid(True);
            else: plt.text(0.5, 0.5, 'No instability scores recorded', ha='center', va='center')

            plt.tight_layout(rect=[0, 0, 1, 0.96]) # Adjust for suptitle
            plt.savefig("cf_al_standalone_results.png");
            print("Saved CF-AL results plot to cf_al_standalone_results.png")
            plt.show();

            print("\n--- CF-AL Detailed Instability Analysis ---")
            for i, analysis in enumerate(detailed_history_cf_al.get('instability_analysis',[])):
                if analysis and analysis.get('samples_selected', 0) > 0 :
                    print(f"Query Round {i+1} Selection:")
                    print(f"  Samples Selected: {analysis['samples_selected']}")
                    if 'mean_instability' in analysis:
                        print(f"  Mean Instability: {analysis['mean_instability']:.4f}, Std: {analysis['std_instability']:.4f}")
                        print(f"  Max Instability: {analysis['max_instability']:.4f}, Min: {analysis['min_instability']:.4f}")
    print("--- CF-AL Block End ---")