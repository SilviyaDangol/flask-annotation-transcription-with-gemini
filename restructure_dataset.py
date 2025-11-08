import os
import shutil

def restructure_dataset(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    label_file_path = os.path.join(output_dir, 'labels.txt')
    with open(label_file_path, 'w', encoding='utf-8') as label_file:
        image_index = 0

        for filename in sorted(os.listdir(input_dir)):
            if filename.endswith('.png'):
                base_name = filename[:-4]  # remove .png
                gt_path = os.path.join(input_dir, base_name + '.gt.txt')
                image_path = os.path.join(input_dir, filename)

                if not os.path.exists(gt_path):
                    print(f"Warning: Missing text for {filename}")
                    continue

                # Read label text
                with open(gt_path, 'r', encoding='utf-8') as f:
                    label = f.read().strip()

                # New image name
                new_image_name = f'image{image_index}.png'
                new_image_path = os.path.join(output_dir, new_image_name)

                # Copy image to new location
                shutil.copy(image_path, new_image_path)

                # Write to labels.txt
                label_file.write(f'{new_image_name} {label}\n')

                image_index += 1

    print(f'Done. Processed {image_index} image-label pairs.')

# Example usage
if __name__ == '__main__':
    input_directory = '/run/media/silviya/STORAGE/Nepali dataset'    # Replace with your actual input folder
    output_directory = 'EasyOCRDataset'  # Replace with your desired output folder
    restructure_dataset(input_directory, output_directory)
