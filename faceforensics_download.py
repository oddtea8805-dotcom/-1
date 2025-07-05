#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Downloads FaceForensics++ and DeepFakeDetection public datasets.

Example usage:
    python faceforensics_download.py -d original -t videos -c raw ./downloads

More info: https://github.com/ondyari/FaceForensics
"""

import argparse
import os
import urllib.request
import tempfile
import time
import sys
import json
from tqdm import tqdm
from os.path import join, isfile, dirname

# ---------------- Constants ----------------

FILELIST_URL = 'misc/filelist.json'
DEEPFAKE_DETECTION_URL = 'misc/deepfake_detection_filenames.json'

DEEPFAKES_MODEL_NAMES = ['decoder_A.h5', 'decoder_B.h5', 'encoder.h5']

DATASETS = {
    'original_youtube_videos': 'misc/downloaded_youtube_videos.zip',
    'original_youtube_videos_info': 'misc/downloaded_youtube_videos_info.zip',
    'original': 'original_sequences/youtube',
    'DeepFakeDetection_original': 'original_sequences/actors',
    'Deepfakes': 'manipulated_sequences/Deepfakes',
    'DeepFakeDetection': 'manipulated_sequences/DeepFakeDetection',
    'Face2Face': 'manipulated_sequences/Face2Face',
    'FaceSwap': 'manipulated_sequences/FaceSwap',
    'NeuralTextures': 'manipulated_sequences/NeuralTextures'
}

ALL_DATASETS = list(DATASETS.keys())
COMPRESSION = ['raw', 'c23', 'c40']
TYPE = ['videos', 'masks', 'models']
SERVERS = {
    'EU': 'http://canis.vc.in.tum.de:8100/',
    'EU2': 'http://kaldir.vc.in.tum.de/faceforensics/',
    'CA': 'http://falas.cmpt.sfu.ca:8100/'
}


# ---------------- Argument Parsing ----------------

def parse_args():
    parser = argparse.ArgumentParser(description="Download FaceForensics++ dataset")
    
    parser.add_argument('output_path', type=str, help='Directory to save the dataset')
    parser.add_argument('-d', '--dataset', default='all', choices=ALL_DATASETS + ['all'], help='Dataset to download')
    parser.add_argument('-c', '--compression', default='raw', choices=COMPRESSION, help='Compression type')
    parser.add_argument('-t', '--type', default='videos', choices=TYPE, help='Type of data to download')
    parser.add_argument('-n', '--num_videos', type=int, help='Limit the number of videos downloaded')
    parser.add_argument('--server', default='EU', choices=SERVERS.keys(), help='Server to download from')

    args = parser.parse_args()

    args.base_url = SERVERS[args.server] + 'v3/'
    args.tos_url = SERVERS[args.server] + 'webpage/FaceForensics_TOS.pdf'
    args.deepfakes_model_url = args.base_url + 'manipulated_sequences/Deepfakes/models/'
    
    return args


# ---------------- Helpers ----------------

def reporthook(count, block_size, total_size):
    duration = time.time() - reporthook.start_time
    progress_size = int(count * block_size)
    speed = int(progress_size / (1024 * duration + 1))
    percent = int(count * block_size * 100 / total_size)
    sys.stdout.write(f"\rProgress: {percent}% | {progress_size // (1024 ** 2)} MB | {speed} KB/s | {int(duration)}s elapsed")
    sys.stdout.flush()


def download_file(url, dest_path, report_progress=False):
    os.makedirs(dirname(dest_path), exist_ok=True)
    if isfile(dest_path):
        tqdm.write(f"[SKIP] File already exists: {dest_path}")
        return
    tmp_fd, tmp_file = tempfile.mkstemp(dir=dirname(dest_path))
    os.close(tmp_fd)
    if report_progress:
        reporthook.start_time = time.time()
        urllib.request.urlretrieve(url, tmp_file, reporthook=reporthook)
    else:
        urllib.request.urlretrieve(url, tmp_file)
    os.rename(tmp_file, dest_path)


def download_files(filenames, base_url, output_path):
    os.makedirs(output_path, exist_ok=True)
    for file in tqdm(filenames, desc="Downloading files"):
        url = base_url + file
        path = join(output_path, file)
        download_file(url, path, report_progress=True)


# ---------------- Main Function ----------------

def main(args):
    print(f"⚠️  You must agree to the terms at: {args.tos_url}")
    input("Press ENTER to continue or CTRL+C to cancel...")

    datasets_to_download = [args.dataset] if args.dataset != 'all' else ALL_DATASETS

    for dataset in datasets_to_download:
        dataset_path = DATASETS[dataset]

        if 'original_youtube_videos' in dataset:
            print(f"📦 Downloading YouTube videos zip: {dataset}")
            suffix = 'info' if 'info' in dataset else ''
            zip_name = f'downloaded_videos{suffix}.zip'
            download_file(args.base_url + dataset_path, join(args.output_path, zip_name), report_progress=True)
            continue

        print(f"📥 Downloading '{args.type}' from dataset: {dataset_path}")

        # Download file list
        if 'DeepFakeDetection' in dataset_path or 'actors' in dataset_path:
            data = json.loads(urllib.request.urlopen(args.base_url + DEEPFAKE_DETECTION_URL).read())
            filelist = data['actors'] if 'actors' in dataset_path else data['DeepFakesDetection']
        else:
            data = json.loads(urllib.request.urlopen(args.base_url + FILELIST_URL).read())
            filelist = ['_'.join(pair) for pair in data]
            if args.type != 'models':
                filelist += ['_'.join(pair[::-1]) for pair in data]

        if args.num_videos:
            filelist = filelist[:args.num_videos]
            print(f"🔢 Limiting to {args.num_videos} videos")

        # Output directories and URLs
        if args.type == 'videos':
            ext = '.mp4'
            url = f"{args.base_url}{dataset_path}/{args.compression}/videos/"
            output_dir = join(args.output_path, dataset_path, args.compression, 'videos')
        elif args.type == 'masks':
            if 'original' in dataset:
                tqdm.write("⚠️ Masks not available for original data. Skipping...")
                continue
            ext = '.mp4'
            url = f"{args.base_url}{dataset_path}/masks/videos/"
            output_dir = join(args.output_path, dataset_path, 'masks', 'videos')
        else:  # models
            if dataset != 'Deepfakes':
                tqdm.write("❌ Models are only available for Deepfakes.")
                continue
            ext = ''
            url = args.deepfakes_model_url
            output_dir = join(args.output_path, dataset_path, 'models')

        filenames = [f + ext for f in filelist] if ext else filelist
        download_files(filenames, url, output_dir)


# ---------------- Entry Point ----------------

if __name__ == "__main__":
    args = parse_args()
    main(args)
