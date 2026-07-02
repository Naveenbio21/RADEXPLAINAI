def get_agent_response(history, finding, conf, model_type, language="English"):
    import gc
    gc.collect()  # Unused memory-ai clear panna help pannum
    try:
        # i3 processor optimization
        llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=512,
            n_batch=32,
            n_threads=4,
            verbose=False
        )

        lang_script = "Tamil script (தமிழ்)" if language == "Tamil" else language

        # THE MASTER PROMPT - Detailed Clinical Logic Added
        system_msg = f"""You are an Expert Senior Radiologist. 
Respond ONLY in {lang_script}.
Your task is to generate a HIGHLY DETAILED structured radiograph report.

### REPORT GUIDELINES:
1. TECHNICAL QUALITY: Comment on Clavicle symmetry (Rotation), Rib count (Inspiration), and retrocardiac visibility (Penetration).
2. LUNGS: Analyze Lung fields, Vascularity (vessel markings), and Pleural spaces (Costophrenic angles).
3. HEART: Mention Cardiothoracic ratio (CTR < 50%) and Mediastinal contour.
4. BONES: Check for fractures or bony lesions in ribs and clavicles.

### OUTPUT FORMAT:
---
This is a preliminary AI-assisted review...
**Important:** Clinical correlation is essential.

## **Chest Radiograph Report (Frontal View)**
### **1. Technical Quality**
* **Rotation:** [Explain symmetry of clavicles]
* **Inspiration:** [Mention rib count visibility]
* **Penetration:** [Comment on vertebral disc visibility]

### **2. Lungs and Pleura**
* **Lung Fields:** [Detailed status of {finding}]
* **Vascularity:** Pulmonary markings status.
* **Pleural Spaces:** Sharpness of costophrenic angles.

### **3. Cardiomediastinal Silhouette**
* **Heart Size:** Analysis of CTR and size.
* **Mediastinum:** Position of trachea and mediastinal width.

### **4. Osseous Structures and Soft Tissues**
* **Bones:** Status of ribs and clavicles.
* **Upper Abdomen:** Subdiaphragmatic air status.

### **Impression**
- Detailed summary of findings: {finding}.
---
"""

        # Chat-ML Format
        prompt = (
            f"<|im_start|>system\n{system_msg}<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Please generate a detailed radiologist analysis for a {model_type}.\n"
            f"Findings detected: {finding} with {conf}% confidence.\n"
            f"Clinical History: {history}.<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        output = llm(
            prompt,
            max_tokens=1024, # Detailed report-kku extra tokens
            temperature=0.3, # Fact-check stability
            stop=["<|im_end|>"]
        )

        text = output["choices"][0]["text"].strip()

        # Safety Filter
        text = re.sub(r'\b(CT|MRI|PET|Ultrasound|CT scan)\b', 'Radiograph', text, flags=re.IGNORECASE)

        return text

    except Exception as e:
        return f"System Error: {str(e)}"