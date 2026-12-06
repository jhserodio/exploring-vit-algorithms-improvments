#!/usr/bin/env python3
"""Phase 5 technical-only metric contract for future sandbox experiments.

A numeric record may represent spatial annotation coverage, operator error,
or wall-clock smoke. It can NEVER assert medical performance, real WSI
coordinate, or GPU execution without independent validation.
"""
from __future__ import annotations

import hashlib
import math

from phase2_orca import HarnessContractError, canonical_json, require
from phase5_provenance import digest, assert_unknown_physical

KINDS={
    "mask_foreground_retained_fraction":("ratio",0,1),
    "mask_foreground_pixel_count":("pixels",0,None),
    "operator_max_abs_error":("fp32_abs",0,None),
    "operator_relative_l2_error":("ratio",0,None),
    "cpu_probe_latency_ms":("milliseconds",0,None),
}


def make_coverage_metric(node: dict) -> dict:
    require(node["role"]=="derived" and node["derived_kind"]=="mask_patch_coverage",
            "metric source must be actual mask-derived measurement")
    return {
        "schema_version":1,
        "scope":"technical_instrumentation_only",
        "dataset_id":"ORCA_512x512",
        "source_pair_id":node["source_pair_id"],
        "source_record_id":node["node_id"],
        "source_record_sha256":node["measurement_record_sha256"],
        "split":node["split"],
        "case_id":node["case_id"],
        "metric_name":"mask_foreground_retained_fraction",
        "unit":"ratio",
        "value":node["measurement"]["retained_white_fraction"],
        "preprocess_revision":node["transform"]["preprocessing_revision"],
        "requested_device":"cpu",
        "actual_device":"cpu",
        "gpu_verified":False,
        "clinical_validated":False,
        "clinical_label_mapping":"unknown",
        "wsi_metadata":{
            "x":None,"y":None,"level":None,"magnification":None,
            "micrometers_per_pixel":None,"evidence_id":None},
        "image_or_mask_created":False,
    }


def validate_technical_metric(metric: dict, lineage: list[dict]) -> None:
    require(type(metric) is dict, "technical metric must be an object")
    expected={
        "schema_version","scope","dataset_id","source_pair_id",
        "source_record_id","source_record_sha256","split","case_id",
        "metric_name","unit","value","preprocess_revision",
        "requested_device","actual_device","gpu_verified",
        "clinical_validated","clinical_label_mapping","wsi_metadata",
        "image_or_mask_created",
    }
    require(set(metric)==expected, "metric has unsupported/missing fields (possibly clinical)")
    require(metric["schema_version"]==1
            and metric["scope"]=="technical_instrumentation_only"
            and metric["dataset_id"]=="ORCA_512x512"
            and metric["clinical_validated"] is False
            and metric["clinical_label_mapping"]=="unknown"
            and metric["image_or_mask_created"] is False,
            "a technical metric cannot claim medical annotation or create images")
    require(metric["requested_device"]==metric["actual_device"]=="cpu"
            and metric["gpu_verified"] is False,
            "GPU execution cannot be inferred from Phase 5 CPU provenance")
    assert_unknown_physical(metric["wsi_metadata"])
    kind=metric["metric_name"]
    require(kind in KINDS,"unsupported metric name; clinical efficacy metrics forbidden")
    unit,lower,upper=KINDS[kind]
    value=metric["value"]
    require(metric["unit"]==unit and type(value) in (float,int)
            and math.isfinite(value) and value>=lower
            and (upper is None or value<=upper),
            "invalid finite technical metric value/range")
    if kind=="mask_foreground_pixel_count":
        require(type(value) is int, "pixel count must be an integer")
    lookup={node["node_id"]:node for node in lineage}
    source=lookup.get(metric["source_record_id"])
    require(source is not None and source["role"]=="derived",
            "metric references unknown/unmeasured source")
    require(source["derived_kind"]=="mask_patch_coverage"
            and source["measurement_record_sha256"]==metric["source_record_sha256"],
            "metric provenance mismatch")
    require(metric["source_pair_id"]==source["source_pair_id"]
            and metric["case_id"]==source["case_id"]
            and metric["split"]==source["split"]
            and metric["preprocess_revision"]==source["transform"]["preprocessing_revision"],
            "metric metadata does not inherit source identity")
    if kind=="mask_foreground_retained_fraction":
        require(metric["value"]==source["measurement"]["retained_white_fraction"],
                "annotation coverage metric does not match source")
    elif kind=="mask_foreground_pixel_count":
        require(metric["value"]==source["measurement"]["cropped_white_pixels"],
                "foreground count does not match source")
    # Non-coverage metrics require an appropriate measured source contract
    # in future phases; do not reinterpret a mask coverage measurement.
    else:
        raise HarnessContractError(
            "operation/timing metrics require future operation-specific provenance")
