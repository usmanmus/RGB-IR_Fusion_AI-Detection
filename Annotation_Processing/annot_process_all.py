import os
import glob
import json
import tqdm
import shutil


def polygon2rectangle(json_file):
    with open(json_file, 'r') as file:
        try:
            data = json.load(file)
        except json.JSONDecodeError:
            print(f" Invalid JSON: {json_file}")
            return

    if "shapes" not in data:
        return

    allowed_labels = {"active pig", "resting pig", "excreting pig"}
    new_shapes = []

    for shape in data["shapes"]:
        if shape["label"] not in allowed_labels:
            continue

        if shape.get("shape_type") == "polygon":
            points = shape["points"]
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]

            rect = {
                "label": shape["label"],
                "points": [[min(x_coords), min(y_coords)], [max(x_coords), max(y_coords)]],
                "shape_type": "rectangle"
            }
            new_shapes.append(rect)
        elif shape.get("shape_type") == "rectangle":
            new_shapes.append(shape)

    data["shapes"] = new_shapes

    with open(json_file, 'w') as file:
        json.dump(data, file, indent=2)


def labelme2coco(image_list, coco_path):
    images, annotations = [], []
    label_map = {"active pig": 1, "resting pig": 2, "excreting pig": 3}
    img_id, obj_id = 0, 0

    for img_path in tqdm.tqdm(image_list, desc=f"Converting to COCO"):
        file_name = os.path.basename(img_path)
        json_path = os.path.splitext(img_path)[0] + ".json"
        if not os.path.exists(json_path):
            continue

        with open(json_path, 'r') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                continue

        if "imageWidth" not in data or "imageHeight" not in data:
            continue

        images.append({
            "id": img_id,
            "file_name": file_name,
            "width": data["imageWidth"],
            "height": data["imageHeight"]
        })

        for shape in data.get("shapes", []):
            if shape.get("shape_type") != "rectangle":
                continue
            label = shape["label"]
            if label not in label_map:
                continue

            category_id = label_map[label]
            box = shape["points"]
            x1, y1 = min(box[0][0], box[1][0]), min(box[0][1], box[1][1])
            x2, y2 = max(box[0][0], box[1][0]), max(box[0][1], box[1][1])
            w, h = x2 - x1, y2 - y1

            annotations.append({
                "id": obj_id,
                "image_id": img_id,
                "category_id": category_id,
                "bbox": [x1, y1, w, h],
                "area": w * h,
                "iscrowd": 0
            })
            obj_id += 1

        img_id += 1

    coco = {
        "info": {"description": "YOLO Dataset"},
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "active pig"},
            {"id": 2, "name": "resting pig"},
            {"id": 3, "name": "excreting pig"}
        ]
    }

    os.makedirs(os.path.dirname(coco_path), exist_ok=True)
    with open(coco_path, 'w') as f:
        json.dump(coco, f, indent=2)


def coco2yolo(coco_json, output_img_dir, output_lbl_dir, source_dir):
    with open(coco_json, 'r') as f:
        data = json.load(f)

    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_lbl_dir, exist_ok=True)

    img_id_to_name = {img["id"]: img["file_name"] for img in data["images"]}
    label_map = {img_id: [] for img_id in img_id_to_name}

    for ann in data["annotations"]:
        img_id = ann["image_id"]
        img = next(img for img in data["images"] if img["id"] == img_id)
        x, y, w, h = ann["bbox"]

        norm = [
            (x + w / 2) / img["width"],
            (y + h / 2) / img["height"],
            w / img["width"],
            h / img["height"]
        ]

        label_map[img_id].append(f"{ann['category_id'] - 1} {' '.join(f'{v:.6f}' for v in norm)}")

    for img_id, lines in label_map.items():
        file_name = img_id_to_name[img_id]
        stem = os.path.splitext(file_name)[0]

        label_path = os.path.join(output_lbl_dir, stem + ".txt")
        with open(label_path, 'w') as f:
            f.write("\n".join(lines))

        src = os.path.join(source_dir, file_name)
        dst = os.path.join(output_img_dir, file_name)
        if os.path.exists(src):
            shutil.copy(src, dst)


def convert_raw_to_yolo(input_path, output_path, tag):
    image_files = sorted(glob.glob(os.path.join(input_path, "*.tiff")))
    coco_path = os.path.join(input_path, "coco", f"{tag}_coco.json")

    print(f"{tag.upper()}: Rectifying polygons to rectangles...")
    for img in tqdm.tqdm(image_files, desc=f"{tag.upper()} Step 1"):
        json_file = os.path.splitext(img)[0] + ".json"
        if os.path.exists(json_file):
            polygon2rectangle(json_file)

    print(f" {tag.upper()}: Creating COCO json...")
    labelme2coco(image_files, coco_path)

    print(f" {tag.upper()}: Generating YOLO txt and copying images...")
    coco2yolo(
        coco_json=coco_path,
        output_img_dir=output_path,
        output_lbl_dir=os.path.join(output_path, "labels"),
        source_dir=input_path
    )


def prepare_feature_data(rgb_label_dir, feature_raw_dir, feature_out_dir):
    os.makedirs(feature_out_dir, exist_ok=True)
    os.makedirs(os.path.join(feature_out_dir, "labels"), exist_ok=True)

    for file in glob.glob(os.path.join(feature_raw_dir, "*.tiff")):
        stem = os.path.splitext(os.path.basename(file))[0]
        label_file = os.path.join(rgb_label_dir, stem + ".txt")
        if os.path.exists(label_file):
            shutil.copy(label_file, os.path.join(feature_out_dir, "labels", stem + ".txt"))
        shutil.copy(file, os.path.join(feature_out_dir, stem + ".tiff"))

    print(f" FEATURE images copied from {feature_raw_dir}")
    print(f"FEATURE labels reused from {rgb_label_dir}")


def prepare_pixel_data(feature_label_dir, pixel_raw_dir, pixel_out_dir):
    os.makedirs(pixel_out_dir, exist_ok=True)
    os.makedirs(os.path.join(pixel_out_dir, "labels"), exist_ok=True)

    for file in glob.glob(os.path.join(pixel_raw_dir, "*.tiff")):
        stem = os.path.splitext(os.path.basename(file))[0]

        label_src = os.path.join(feature_label_dir, stem + ".txt")
        label_dst = os.path.join(pixel_out_dir, "labels", stem + ".txt")
        image_dst = os.path.join(pixel_out_dir, stem + ".tiff")

        if os.path.exists(label_src):
            shutil.copy(label_src, label_dst)

        if not os.path.exists(image_dst):
            shutil.copy(file, image_dst)

    print(f"PIXEL images copied from {pixel_raw_dir}")
    print(f"PIXEL labels reused from {feature_label_dir}")


if __name__ == "__main__":
    # === Input folders ===
    rgb_raw = r"C:\Users\HP\Desktop\Musa\RGB"
    ir_raw = r"C:\Users\HP\Desktop\Musa\IR"
    feature_raw = r"C:\Users\HP\Desktop\Musa\densefuse_unregistered"
    feature_reg = r"C:\Users\HP\Desktop\Musa\densefuse_w2"
    pixel2_raw = r"C:\Users\HP\Desktop\Musa\raft2\hsv2_fused"

    # === Output folders ===
    rgb_out = r"C:\Users\HP\Desktop\Musa\RGB_new"
    ir_out = r"C:\Users\HP\Desktop\Musa\IR_new"
    feature_out = r"C:\Users\HP\Desktop\Musa\2_FEATURE"
    feature_reg_out = r"C:\Users\HP\Desktop\Musa\FEATURE"
    pixel_out = r"C:\Users\HP\Desktop\Musa\2_PIXEL2"

    # Step 1: RGB
    convert_raw_to_yolo(rgb_raw, rgb_out, tag="rgb")

    # Step 2: IR
    convert_raw_to_yolo(ir_raw, ir_out, tag="ir")

    # Step 3: FEATURE (unregistered DenseFuse)
    prepare_feature_data(
        rgb_label_dir=os.path.join(rgb_out, "labels"),
        feature_raw_dir=feature_raw,
        feature_out_dir=feature_out
    )

    # Step 4: FEATURE (registered DenseFuse)
    prepare_feature_data(
        rgb_label_dir=os.path.join(rgb_out, "labels"),
        feature_raw_dir=feature_reg,
        feature_out_dir=feature_reg_out
    )

    # Step 5: PIXEL
    prepare_pixel_data(
        feature_label_dir=os.path.join(feature_reg_out, "labels"),
        pixel_raw_dir=pixel2_raw,
        pixel_out_dir=pixel_out
    )

    print("\nALL DONE : RGB, IR, FEATURE (unregistered & registered), and PIXEL2 datasets ready.")
