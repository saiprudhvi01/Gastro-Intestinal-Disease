import os
import random
import shutil

def reduce_dataset():
    base_path = "/home/sai-prudhvi-bodempudi/Downloads/archive/gastrovision_pipeline/outputs/prediction_split"
    
    # Get all categories
    categories = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
    
    total_deleted = 0
    total_kept = 0
    
    print("=== REDUCING DATASET BY 50% ===")
    
    for category in categories:
        category_path = os.path.join(base_path, category)
        
        # Get both yes and no subdirectories
        for subcategory in ['yes', 'no']:
            subcategory_path = os.path.join(category_path, subcategory)
            if os.path.exists(subcategory_path):
                images = [f for f in os.listdir(subcategory_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]
                
                if images:
                    # Calculate how many to delete (50%)
                    num_to_delete = len(images) // 2
                    images_to_delete = random.sample(images, num_to_delete)
                    
                    print(f"\n{category}/{subcategory}: {len(images)} total images")
                    print(f"  Deleting {len(images_to_delete)} images (50%)")
                    
                    # Delete selected images
                    for img in images_to_delete:
                        img_path = os.path.join(subcategory_path, img)
                        os.remove(img_path)
                        total_deleted += 1
                    
                    print(f"  Keeping {len(images) - len(images_to_delete)} images (50%)")
                    total_kept += len(images) - len(images_to_delete)
                else:
                    print(f"\n{category}/{subcategory}: No images found")
    
    print(f"\n=== SUMMARY ===")
    print(f"Total images deleted: {total_deleted}")
    print(f"Total images remaining: {total_kept}")
    print(f"Reduction: {total_deleted + total_kept} → {total_kept} images ({((total_deleted/(total_deleted + total_kept))*100):.1f}% reduction)")

if __name__ == "__main__":
    reduce_dataset()
