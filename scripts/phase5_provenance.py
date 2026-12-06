#!/usr/bin/env python3
"""Phase 5 ORCA provenance, split isolation, transformation lineage.

Operates only on existing, locked ORCA image/mask files. No generation of
images, annotations or model predictions. Outputs metadata, not pixel data.
Clinical meaning, physical WSI coordinates and redistribution rights MUST
remain unknown until independently supported by source evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from phase2_orca import (
    HarnessContractError, build_manifest, canonical_json,
    sha256_file, spatial_coverage, validate_manifest, require
)

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "experiments/fixtures/orca-manifest.json"
POLICY = ROOT / "experiments/configs/orca-provenance-policy.json"
LOCK = ROOT / "experiments/configs/orca-source-lock.json"
DATASET = ROOT / "ORCA_512x512"
HASH = re.compile(r"[a-f0-9]{64}\Z")
CASE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}\Z")

TRANSFORM = {
    "operation": "mask_patch_coverage",
    "preprocessing_revision": "dinov2-v0-592-518-catmullrom-mask-nearest-v1",
    "source_size": [512, 512],
    "resized_size": [592, 592],
    "crop_xy": [37, 37],
    "crop_size": [518, 518],
    "patch_size": 14,
    "patch_grid": [37, 37],
    "rgb_interpolation": "CatmullRom",
    "mask_interpolation": "Nearest",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_stem(path: str) -> str:
    return Path(path).stem


def slide_id(image_path: str) -> str:
    stem = file_stem(image_path)
    require(re.fullmatch(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-.+_[01]", stem) is not None,
            "unrecognized slide/core filename")
    return stem.rsplit("_", 1)[0]


def pair_id(pair: dict) -> str:
    return digest({
        "image_sha256": pair["image_sha256"],
        "mask_sha256": pair["mask_sha256"],
    })


def validate_source_policy(policy: dict) -> None:
    require(type(policy) is dict and policy.get("schema_version") == 1
            and policy.get("dataset_id") == "ORCA_512x512"
            and policy.get("record_revision") == "orca-provenance-v1",
            "unsupported provenance policy")
    source = policy["source"]
    require(source["official_dataset_url"] == "https://sites.google.com/unibas.it/orca/home",
            "dataset origin changed without review")
    require(source["paper_doi"] == "10.3390/app10228285",
            "unexpected original ORCA citation")
    require(len(source["paper_mask_classes_reported"]) == 3,
            "original publication class description missing")
    copy = policy["repository_copy"]
    require(copy["pairs"] == 200 and copy["source_image_size"] == [512,512]
            and copy["actual_mask_values"] == [0,255],
            "ORCA source layout/technical mask contract drift")
    require(copy["binary_mask_conversion_trace"] == "not_provided"
            and copy["original_source_file_hash_matches_official_download"] == "not_verified"
            and copy["clinical_label_mapping"] == "unknown",
            "unverified conversion history or clinical mapping promoted to fact")
    require(copy["pixel_value_semantics"] == {
        "0": "technical_binary_background_only",
        "255": "technical_binary_foreground_only",
    }, "unsupported clinical interpretation of mask pixels")
    split = policy["split_policy"]
    require(split["identity_level"] == "tcga_case_from_filename"
            and split["preserve_existing_split"] is True
            and split["forbid_case_cross_split"] is True
            and split["forbid_slide_cross_split"] is True
            and split["forbid_exact_duplicate_bytes"] is True
            and split["forbid_declared_derivative_cross_split"] is True,
            "dataset isolation rules weakened")
    physical = policy["physical_origin"]
    require(physical["status"] == "unverified"
            and physical["coordinate_system"] == "local_512x512_pixel_coordinates_only",
            "WSI physical provenance is not verified")
    for k in ("wsi_x","wsi_y","wsi_level","magnification",
              "micrometers_per_pixel","evidence_id"):
        require(physical[k] is None, f"physical field {k} cannot be invented")
    rights = policy["redistribution"]
    require(rights["status"] == "permission_not_confirmed"
            and rights["decision"] == "do_not_redistribute_new_copies"
            and rights["explicit_license_url"] is None
            and rights["preexisting_originals_in_public_git"] is True
            and rights["remove_or_rehost_without_owner_approval"] is False,
            "rights not independently established: fail closed")
    require(policy.get("clinical_evaluation_allowed") is False
            and policy.get("annotator_verified_against_original") is False,
            "clinical evaluation unsupported by this provenance")
    evidence = {entry["id"]:entry for entry in policy.get("evidence",[])}
    require(set(evidence) == {"official_orca_site","martino_2020","local_manifest"},
            "missing source evidence entries")
    require(evidence["official_orca_site"]["url"] == source["official_dataset_url"]
            and evidence["martino_2020"]["url"] == source["paper_url"],
            "source citations disagree with policy")


def check_locked_dataset(root: Path, lock: dict) -> str:
    require(lock["schema_version"] == 1 and lock["dataset_id"] == "ORCA_512x512",
            "wrong ORCA lock")
    require(lock["pair_count"] == 200 and lock["train_pairs"] == 100
            and lock["test_pairs"] == 100 and lock["case_identifiers"] == 101,
            "source pair/case lock mismatch")
    require(lock["mask_value_set"] == [0,255]
            and lock["redistribution"] == "not_independently_authorized",
            "source label/rights lock mismatch")
    require(root.resolve() == DATASET.resolve(),
            "Git-tree lock requires original checked-out ORCA path")
    try:
        recorded = subprocess.check_output(
            ["git", "rev-parse", "HEAD:ORCA_512x512"],
            cwd=ROOT, text=True, stderr=subprocess.PIPE).strip()
    except (OSError,subprocess.CalledProcessError) as error:
        raise HarnessContractError(f"cannot validate original ORCA Git tree: {error}") from error
    require(re.fullmatch(r"[a-f0-9]{40}", recorded) is not None,
            "invalid ORCA Git tree SHA")
    require(recorded == lock["git_tree_sha"], "ORCA bytes/tree changed since lock")
    return recorded


def original_node(pair: dict) -> dict:
    pid=pair_id(pair)
    return {
        "node_id":"original:"+pid,
        "role":"original",
        "source_pair_id":pid,
        "parent_id":None,
        "split":pair["split"],
        "case_id":pair["case_id"],
        "slide_id":slide_id(pair["image_path"]),
        "core_id":pair["core_id"],
        "image_sha256":pair["image_sha256"],
        "mask_sha256":pair["mask_sha256"],
        "image_path":pair["image_path"],
        "mask_path":pair["mask_path"],
        "source_size":[512,512],
        "binary_labels":[0,255],
        "clinical_label_semantics":"not_proven_for_binary_variant",
        "wsi_origin": {
            "x":None,"y":None,"level":None,"magnification":None,
            "micrometers_per_pixel":None,"evidence_id":None,
        },
        "derived_kind":None,
        "transform":None,
        "measurement":None,
        "measurement_record_sha256":None,
        "created_image_or_mask":False,
    }


def coverage_node(pair: dict, root: Path) -> dict:
    """A *measured numeric* derived record from an existing 512px pair."""
    parent=original_node(pair)
    m=spatial_coverage(pair, root)
    measurement={
        "source_white_pixels":m["source_white_pixels"],
        "resized_white_pixels":m["resized_white_pixels"],
        "cropped_white_pixels":m["cropped_white_pixels"],
        "retained_white_fraction":m["retained_white_fraction"],
        "patch_values_sha256":digest(m["patch_white_fractions"]),
    }
    require(measurement["resized_white_pixels"] >= measurement["cropped_white_pixels"],
            "crop unexpectedly adds white pixels")
    return {
        **parent,
        "node_id":"metric:"+parent["source_pair_id"],
        "role":"derived",
        "parent_id":parent["node_id"],
        "derived_kind":"mask_patch_coverage",
        "transform":dict(TRANSFORM),
        "measurement":measurement,
        "measurement_record_sha256":digest({
            "parent":parent["node_id"],
            "transform":TRANSFORM,
            "measurement":measurement,
        }),
    }


def planned_crop_node(pair: dict, box: tuple[int,int,int,int],
                      output_size: tuple[int,int]) -> dict:
    """Register intention to crop an EXISTING image, without making pixels."""
    parent=original_node(pair)
    x,y,w,h=box
    outw,outh=output_size
    require(all(type(v) is int for v in (x,y,w,h,outw,outh))
            and x >= 0 and y >= 0 and w>0 and h>0
            and x+w <= 512 and y+h <= 512 and outw>0 and outh>0,
            "invalid source-derived crop coordinates")
    transform={
        "operation":"crop_plan",
        "source_size":[512,512],
        "source_xywh":[x,y,w,h],
        "output_size":[outw,outh],
        "image_interpolation":"CatmullRom",
        "mask_interpolation":"Nearest",
        "note":"only metadata, not a generated image or annotation",
    }
    return {
        **parent,
        "node_id":"plan:"+digest({"parent":parent["node_id"],"transform":transform}),
        "role":"derived","parent_id":parent["node_id"],
        "derived_kind":"crop_plan","transform":transform,
        "measurement":None,
        "measurement_record_sha256":None,
    }


def validate_lineage(nodes: list[dict], manifest: dict) -> dict:
    """Validate source ancestry, split isolation and exact duplicate bytes.

    Detects declared descendants; unknown/unregistered visual near-duplicates
    cannot be ruled out from filenames/hashes alone.
    """
    require(isinstance(nodes,list), "lineage must be a list")
    registered={}
    cases={}
    slides={}
    image_hashes={}
    mask_hashes={}
    pair_ids=set()
    for p in manifest["pairs"]:
        original=original_node(p)
        require(original["node_id"] not in registered, "duplicate pair identity")
        registered[original["node_id"]]=original
    require(len(registered)==200, "expected 200 unique original pairs")
    for p in manifest["pairs"]:
        require(p["image_sha256"] not in image_hashes,
                "duplicate source RGB bytes in different pairs")
        require(p["mask_sha256"] not in mask_hashes,
                "duplicate source annotation bytes in different pairs")
        image_hashes[p["image_sha256"]]=p["split"]
        mask_hashes[p["mask_sha256"]]=p["split"]
        case=p["case_id"]
        slide=slide_id(p["image_path"])
        require(case not in cases or cases[case]==p["split"],
                "TCGA case leakage across splits")
        require(slide not in slides or slides[slide]==p["split"],
                "slide leakage across splits")
        cases[case]=p["split"]
        slides[slide]=p["split"]
        pair_ids.add(pair_id(p))
    index={}
    for node in nodes:
        require(type(node) is dict and type(node.get("node_id")) is str
                and node["node_id"] not in index, "invalid or duplicate lineage ID")
        index[node["node_id"]]=node
    require(len(nodes) >= 200, "incomplete original provenance graph")
    for id, expected in registered.items():
        require(id in index and index[id]==expected,
                "original lineage not identical to locked source")
    checked_derivatives=0
    for node in nodes:
        if node["role"] == "original":
            require(node["node_id"] in registered, "unregistered original image/mask")
            continue
        require(node["role"] == "derived", "unknown lineage role")
        parent=index.get(node.get("parent_id"))
        require(parent is not None, "derived record without registered parent")
        require(parent["role"] == "original", "lineage requires original source")
        for key in ("source_pair_id","case_id","slide_id","core_id","split",
                    "image_sha256","mask_sha256","image_path","mask_path",
                    "source_size","binary_labels","clinical_label_semantics","wsi_origin"):
            require(node.get(key)==parent[key],
                    f"derivation cannot change its source provenance: {key}")
        require(node["source_pair_id"] in pair_ids,
                "derived record has unknown source pair")
        require(node.get("created_image_or_mask") is False,
                "new image/mask cannot be asserted by a metadata-only record")
        assert_unknown_physical(node["wsi_origin"])
        kind=node.get("derived_kind")
        if kind=="mask_patch_coverage":
            require(node.get("node_id")=="metric:"+node["source_pair_id"],
                    "incorrect mask metric lineage ID")
            require(node.get("transform")==TRANSFORM,
                    "mask spatial transform changed without provenance")
            met=node.get("measurement")
            require(type(met) is dict and set(met)=={
                "source_white_pixels","resized_white_pixels","cropped_white_pixels",
                "retained_white_fraction","patch_values_sha256"},
                "invalid spatial coverage metrics shape")
            src,resized,cropped=(met[k] for k in
                    ("source_white_pixels","resized_white_pixels","cropped_white_pixels"))
            require(all(type(k) is int and k>=0 for k in (src,resized,cropped))
                    and cropped<=resized, "invalid foreground pixel statistics")
            retained=met["retained_white_fraction"]
            require(type(retained) in (int,float)
                    and 0 <= retained <= 1
                    and abs(retained - (cropped/resized if resized else 1.0)) < 1e-12,
                    "inconsistent retained annotation fraction")
            require(type(met["patch_values_sha256"]) is str
                    and HASH.fullmatch(met["patch_values_sha256"]),
                    "missing numeric coverage digest")
            require(node.get("measurement_record_sha256")==digest({
                "parent":parent["node_id"],
                "transform":TRANSFORM,
                "measurement":met,
            }), "derived spatial metrics provenance digest mismatch")
        elif kind=="crop_plan":
            require(node.get("measurement") is None
                    and node.get("measurement_record_sha256") is None,
                    "crop plan cannot claim measurements")
            t=node.get("transform")
            require(type(t) is dict and t.get("operation")=="crop_plan"
                    and t.get("source_size")==[512,512]
                    and t.get("mask_interpolation")=="Nearest",
                    "invalid source-derived crop plan")
            box=t.get("source_xywh")
            out=t.get("output_size")
            require(type(box) is list and len(box)==4
                    and type(out) is list and len(out)==2,
                    "invalid crop geometry")
            x,y,w,h=box
            require(all(type(v) is int for v in box+out) and
                    x>=0 and y>=0 and w>0 and h>0 and
                    x+w<=512 and y+h<=512 and min(out)>0,
                    "crop plan exceeds original image bounds")
            require(node["node_id"]=="plan:"+digest({
                "parent":parent["node_id"],"transform":t}),
                "unverifiable crop transformation digest")
        else:
            raise HarnessContractError("unknown derived transform kind")
        checked_derivatives+=1
    return {
        "original_pairs":len(registered),
        "derivative_records":checked_derivatives,
        "tcga_case_groups":len(cases),
        "slide_groups":len(slides),
        "cross_split_case_leaks":0,
        "cross_split_slide_leaks":0,
        "exact_duplicate_rgb_files":0,
        "exact_duplicate_mask_files":0,
        "cross_split_declared_derivative_leaks":0,
    }


def assert_unknown_physical(physical: dict) -> None:
    require(type(physical) is dict and set(physical)=={
        "x","y","level","magnification","micrometers_per_pixel","evidence_id"},
        "physical metadata incomplete")
    require(all(value is None for value in physical.values()),
            "unknown WSI position, magnification or µm/px cannot be fabricated")


def audit(manifest: dict, root: Path, policy: dict, lock: dict,
          *, with_coverage: bool = True) -> tuple[dict,list[dict]]:
    validate_source_policy(policy)
    validate_manifest(manifest, root, content_check=True)
    tree=check_locked_dataset(root,lock)
    require(len({p["case_id"] for p in manifest["pairs"]})==101,
            "TCGA case group count changed")
    sources=[original_node(p) for p in manifest["pairs"]]
    derivatives=[coverage_node(p,root) for p in manifest["pairs"]] if with_coverage else []
    lineage=sources+derivatives
    stats=validate_lineage(lineage,manifest)
    require(stats["slide_groups"]==101, "unexpected distinct slide group count")
    full={
        "schema_version":1,
        "dataset_id":"ORCA_512x512",
        "validation":"passed",
        "audit_scope":"provenance_integrity_not_clinical_evaluation",
        "source_tree_sha":tree,
        "locked_manifest_sha256":sha256_file(MANIFEST),
        "policy_sha256":sha256_file(POLICY),
        **stats,
        "source_image_files_verified":200,
        "source_annotation_files_verified":200,
        "actual_mask_values":[0,255],
        "original_paper_has_three_classes":True,
        "clinical_binary_mapping_verified":False,
        "wsi_physical_coordinates_verified":False,
        "redistribution_rights_verified":False,
        "new_images_or_masks_created":False,
        "allow_new_redistribution":False,
        "ci_artifact_contains_case_ids":False,
        "limitations":[
            "Case/slide groups inferred from filenames; cannot prove same patient identity externally",
            "Unknown/undeclared perceptual near-duplicates cannot be excluded by exact SHA256",
            "Clinical semantics of the repository's binary labels have not been independently established",
            "No explicit redistribution license for the transformed/original assets was confirmed",
            "No original WSI x/y, pyramid level, magnification or micrometers_per_pixel is available",
        ],
    }
    return full,lineage


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=DATASET)
    parser.add_argument("--manifest",type=Path,default=MANIFEST)
    parser.add_argument("--policy",type=Path,default=POLICY)
    parser.add_argument("--lock",type=Path,default=LOCK)
    parser.add_argument("--summary",type=Path,default=ROOT/"results/phase5/summary.json")
    parser.add_argument("--lineage",type=Path,default=ROOT/"results/phase5/lineage.json")
    options=parser.parse_args()
    try:
        summary,graph=audit(read_json(options.manifest),options.dataset,
                            read_json(options.policy),read_json(options.lock))
        options.summary.parent.mkdir(parents=True,exist_ok=True)
        options.summary.write_text(
            json.dumps(summary,sort_keys=True,indent=2,allow_nan=False)+"\n",
            encoding="utf-8")
        # Local-only detailed lineage; this can expose identifiers in filenames.
        # CI uploads summary.json only. Lineage never exports image pixels.
        options.lineage.parent.mkdir(parents=True,exist_ok=True)
        options.lineage.write_text(
            json.dumps({"schema_version":1,"records":graph},
                       sort_keys=True,indent=2,allow_nan=False)+"\n",
            encoding="utf-8")
        print(json.dumps(summary,indent=2,sort_keys=True))
        return 0
    except (HarnessContractError,OSError,ValueError,KeyError,TypeError,
            subprocess.CalledProcessError) as error:
        print(f"Phase 5 provenance audit FAILED: {error}",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
