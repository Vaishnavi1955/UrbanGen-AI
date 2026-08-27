from typing import Dict, Any, List

RESPONSIBLE_AI_PILLARS = [
    {
        "pillar": "1. Human-in-the-Loop Governance",
        "principle": "Mandatory Human Oversight",
        "description": "UrbanGen AI is strictly a Decision-Support System. AI recommendations cannot autonomously implement, zone, or commit public funds. Qualified municipal urban planners and civil engineers must review all generated candidates."
    },
    {
        "pillar": "2. Data Provenance & Lineage",
        "principle": "Full Traceability",
        "description": "Every spatial layer, raster, and vector dataset preserves source attribution, acquisition dates, spatial resolution, CRS, and licensing terms in data_catalog.json."
    },
    {
        "pillar": "3. Model Limitations & Transparency",
        "principle": "Honest Capability Disclosure",
        "description": "The system explicitly discloses resolution limits (30m GSD), spectral coverage, and potential morphological smoothing in neural reconstructions."
    },
    {
        "pillar": "4. Explicit Uncertainty Exposure",
        "principle": "No Fabricated Precision",
        "description": "Outputs disclose confidence bands where technically available or clearly state 'Uncertainty estimation not implemented' rather than fabricating statistical certainty."
    },
    {
        "pillar": "5. Demographic & Spatial Bias Mitigation",
        "principle": "Fair Spatial Representation",
        "description": "Planning models must account for informal settlements, green access disparities, and avoid concentrating environmental hazards near vulnerable populations."
    },
    {
        "pillar": "6. Reproducibility & Auditability",
        "principle": "Deterministic Audit Trail",
        "description": "All generation runs log timestamp, random seed, user scenario parameters, model checkpoint versions, and constraint evaluations to audit_log.json."
    },
    {
        "pillar": "7. Privacy & Public Data Protection",
        "principle": "Aggregate Spatial Data Only",
        "description": "No personally identifiable information (PII) is collected or processed. Population data is strictly aggregated at gridded macro-levels (100m)."
    },
    {
        "pillar": "8. Security & System Integrity",
        "principle": "Tamper-Resistant Pipelines",
        "description": "Checkpoints and datasets are verified against known hash manifests to prevent adversarial spatial poisoning."
    },
    {
        "pillar": "9. Digital Accessibility & Open Standards",
        "principle": "Inclusive Civic Usability",
        "description": "Interfaces adhere to high-contrast GIS themes, standard geospatial formats (GeoTIFF, GeoPackage), and readable data exports."
    },
    {
        "pillar": "10. Environmental & Compute Cost of AI",
        "principle": "Green Computing Awareness",
        "description": "Training lightweight convolutional architectures (<10M parameters) minimizes GPU energy consumption compared to wasteful massive foundation models."
    },
    {
        "pillar": "11. Ethical Grounding & Anti-Fabrication",
        "principle": "Zero Fabricated Facts",
        "description": "Every displayed value carries an explicit badge: [REAL DATA], [MODEL OUTPUT], [USER INPUT], [CALCULATED METRIC], or [NOT AVAILABLE]."
    },
    {
        "pillar": "12. Non-Autonomous Decision Mandate",
        "principle": "Public Accountability",
        "description": "Master plans impact communities for generations. Municipal legal accountability rests solely with human democratic bodies and registered urban planners."
    }
]

def get_responsible_ai_framework() -> List[Dict[str, Any]]:
    """Returns the 12 pillars of the UrbanGen Responsible AI framework."""
    return RESPONSIBLE_AI_PILLARS
