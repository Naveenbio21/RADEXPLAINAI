# utils/report_templates.py

def get_severity(label, confidence):
    if label.upper() == "NORMAL":
        return "None"
    if confidence < 60:
        return "Mild"
    elif confidence < 80:
        return "Moderate"
    else:
        return "Severe"


def get_heatmap_text(label):
    return f"""
The highlighted regions in the heatmap indicate areas where the AI model focused 
to make its prediction. These regions correspond to suspected pathological changes 
associated with {label.lower()}.
"""


def generate_report(xray_type, label, confidence, patient_name="N/A", age="N/A"):
    severity = get_severity(label, confidence)
    heatmap_text = get_heatmap_text(label)

    warning = ""
    if confidence < 50:
        warning = "<p style='color:red;'><b>⚠ Low confidence. Clinical correlation strongly advised.</b></p>"

    findings_dict = {}

    # ---------------- CHEST X-RAY ----------------
    if "Chest" in xray_type:

        # Default structure for chest findings
        findings_dict = {
            "Lungs": "",
            "Heart": "",
            "Diaphragm": "",
            "Pleura": ""
        }

        if label.upper() == "NORMAL":
            findings_dict["Lungs"] = "Lung fields are clear bilaterally."
            findings_dict["Heart"] = "Cardiac silhouette is normal in size and contour."
            findings_dict["Diaphragm"] = "Diaphragm domes are well-defined and normal."
            findings_dict["Pleura"] = "No pleural effusion or consolidation."
            impression = "No active cardiopulmonary abnormality."

        elif label.upper() == "PNEUMONIA":
            findings_dict["Lungs"] = "Patchy or localized airspace opacities present."
            findings_dict["Heart"] = "Cardiac silhouette within normal limits."
            findings_dict["Diaphragm"] = "Diaphragm may appear obscured in affected regions."
            findings_dict["Pleura"] = "No significant pleural effusion."
            impression = "Findings suggest pneumonia."

        elif label.upper() == "TB":
            findings_dict["Lungs"] = "Upper lobe opacities with possible cavitation."
            findings_dict["Heart"] = "Cardiac silhouette usually preserved."
            findings_dict["Diaphragm"] = "Diaphragm appears normal or mildly elevated."
            findings_dict["Pleura"] = "No pleural effusion."
            impression = "Suspicious for pulmonary tuberculosis."

        elif label.upper() == "COVID":
            findings_dict["Lungs"] = "Bilateral peripheral ground-glass opacities."
            findings_dict["Heart"] = "Cardiac silhouette within normal limits."
            findings_dict["Diaphragm"] = "Diaphragm may show reduced clarity."
            findings_dict["Pleura"] = "No pleural effusion."
            impression = "Findings consistent with viral pneumonia (COVID pattern)."

        else:
            findings_dict["Lungs"] = "Lung fields evaluated; minor findings noted."
            findings_dict["Heart"] = "Cardiac silhouette normal."
            findings_dict["Diaphragm"] = "Diaphragm normal."
            findings_dict["Pleura"] = "Pleura normal."
            impression = "Unremarkable study."

    # ---------------- LIMB X-RAY ----------------
    else:
        findings_dict = {
            "Bone": "",
            "Soft Tissue": "",
            "Joint": ""
        }

        if label.upper() == "FRACTURE":
            findings_dict["Bone"] = "Discontinuity in bone cortex observed."
            findings_dict["Soft Tissue"] = "Surrounding soft tissue swelling."
            findings_dict["Joint"] = "Possible minor displacement or internal injury."
            impression = "Fracture detected."

        else:
            findings_dict["Bone"] = "Normal cortical continuity."
            findings_dict["Soft Tissue"] = "No fracture or deformity."
            findings_dict["Joint"] = "Joint alignment preserved."
            impression = "No fracture detected."

    # ---------------- BUILD HTML REPORT ----------------
    findings_html = ""
    for key, value in findings_dict.items():
        findings_html += f"<p><b>{key}:</b> {value}</p>"

    return f"""
<h2>RadExplainAI - Clinical Report</h2>

<p><b>Patient Name:</b> {patient_name}</p>
<p><b>Age:</b> {age}</p>
<p><b>Examination:</b> {xray_type}</p>

<hr>

<p><b>Diagnosis:</b> {label}</p>
<p><b>Confidence:</b> {confidence:.2f}%</p>
<p><b>Severity:</b> {severity}</p>

<hr>

<h3>Findings:</h3>
{findings_html}

<h3>Impression:</h3>
<p>{impression}</p>

<h3>AI Heatmap Explanation:</h3>
<p>{heatmap_text}</p>

<hr>

<p style="font-size:12px;color:gray;">
AI-assisted report. Must be verified by a certified radiologist.
</p>

{warning}
"""