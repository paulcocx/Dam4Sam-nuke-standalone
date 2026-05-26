@echo off

echo "Stahuju sam2.1_hiera_tiny.pt checkpoint..."
curl -L -O https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt

echo "Stahuju sam2.1_hiera_small.pt checkpoint..."
curl -L -O https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt

echo "Stahuju sam2.1_hiera_base_plus.pt checkpoint..."
curl -L -O https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt

echo "Stahuju sam2.1_hiera_large.pt checkpoint..."
curl -L -O https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt

echo "Všechny checkpointy jsou staženy."
pause
