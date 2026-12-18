"""
HealthAI - Medical Knowledge Base Generator (Expanded v2.1)
===========================================================
Generates a structured medical knowledge repository following the authoritative clinical schema:
  Disease
  ├── symptoms
  ├── common symptoms
  ├── less common symptoms
  ├── causes
  ├── risk factors
  ├── affected population
  ├── severity
  ├── emergency symptoms
  ├── prevention
  ├── general precautions
  ├── when to seek medical care
  └── reliable sources (WHO, CDC, MedlinePlus/NIH, NHS, ICD-11)
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
KB_DIR = PROJECT_ROOT / "knowledge_base"


def ensure_dirs():
    for sub in ["diseases", "symptoms", "emergency", "prevention", "precautions", "general_health"]:
        (KB_DIR / sub).mkdir(parents=True, exist_ok=True)


def create_expanded_diseases():
    """Generates structured disease records with full clinical schema."""
    diseases = [
        # ======================================================
        # ML-SUPPORTED CONDITIONS (Trained Classes)
        # ======================================================
        {
            "id": "dis_dengue",
            "disease_name": "Dengue",
            "icd_11_code": "1D20",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "Moderate to Life-Threatening (Severe Dengue)",
            "affected_population": "All age groups living in or traveling to tropical and subtropical regions.",
            "symptoms": ["high_fever", "headache", "pain_behind_the_eyes", "joint_pain", "muscle_pain", "skin_rash", "nausea", "vomiting", "fatigue"],
            "common_symptoms": ["Sudden high fever (up to 104°F/40°C)", "Severe frontal headache", "Retro-orbital eye pain", "Severe myalgia and arthralgia ('breakbone fever')"],
            "less_common_symptoms": ["Mild mucosal bleeding (nose or gums)", "Skin petechiae or maculopapular rash", "Diarrhea", "Loss of appetite"],
            "causes": "Dengue virus (DENV-1, DENV-2, DENV-3, DENV-4), an RNA flavivirus transmitted by the bite of infected female Aedes mosquitoes (principally Aedes aegypti).",
            "risk_factors": ["Living in or traveling to tropical climates", "Secondary infection with a different DENV serotype (high risk of severe dengue/DHF)", "Stagnant water near habitation"],
            "emergency_symptoms": [
                "Severe and continuous abdominal pain",
                "Persistent vomiting (unable to retain fluids)",
                "Rapid breathing or respiratory distress",
                "Bleeding gums, epistaxis, or blood in stool/vomitus",
                "Extreme lethargy, restlessness, or altered consciousness"
            ],
            "prevention": [
                "Use insect repellent containing DEET, Picaridin, or IR3535",
                "Wear protective loose-fitting long-sleeved clothing",
                "Empty, cover, and clean water storage containers weekly",
                "Sleep under insecticide-treated bed nets"
            ],
            "general_precautions": [
                "Maintain vigorous oral hydration with oral rehydration salts (ORS), coconut water, and broths",
                "Rest thoroughly and monitor body temperature",
                "Avoid NSAIDs (aspirin, ibuprofen, naproxen) as they increase hemorrhage risk; use acetaminophen under medical guidance"
            ],
            "when_to_seek_care": "Seek immediate hospital evaluation if fever fails to subside after 48 hours or if any warning signs (abdominal tenderness, persistent vomiting, mucosal bleeding) develop.",
            "reliable_sources": [
                {"title": "WHO Dengue and Severe Dengue Fact Sheet (2024)", "organization": "World Health Organization", "url": "https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue", "year": "2024"},
                {"title": "CDC Dengue Clinical Overview", "organization": "Centers for Disease Control and Prevention", "url": "https://www.cdc.gov/dengue/hcp/clinical-overview/index.html", "year": "2024"}
            ]
        },
        {
            "id": "dis_malaria",
            "disease_name": "Malaria",
            "icd_11_code": "1F40",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "High to Critical (P. falciparum medical emergency)",
            "affected_population": "Individuals living in or returning from endemic tropical areas (Sub-Saharan Africa, South Asia, South America). High risk in children under 5 and pregnant women.",
            "symptoms": ["high_fever", "chills", "sweating", "headache", "nausea", "vomiting", "muscle_pain", "diarrhoea"],
            "common_symptoms": ["Paroxysms of shaking chills (cold stage)", "High fever (hot stage)", "Profuse diaphoresis/sweating (sweating stage)", "Fatigue and headache"],
            "less_common_symptoms": ["Jaundice", "Hepatosplenomegaly", "Mild cough", "Dry retching"],
            "causes": "Infection with intracellular protozoan parasites of the genus Plasmodium (P. falciparum, P. vivax, P. malariae, P. ovale, P. knowlesi) transmitted via female Anopheles mosquito bites.",
            "risk_factors": ["Travel to endemic tropical areas without prophylaxis", "Lack of mosquito netting", "Immunocompromised status or pregnancy"],
            "emergency_symptoms": [
                "Cerebral malaria (unconsciousness, convulsions, abnormal posturing)",
                "Severe hemolytic anemia and jaundice",
                "Acute respiratory distress (acidotic breathing)",
                "Hemoglobinuria ('blackwater fever')",
                "Circulatory collapse and shock"
            ],
            "prevention": [
                "Antimalarial chemoprophylaxis (atovaquone-proguanil, doxycycline) prior to travel",
                "Insecticide-treated bed nets (ITNs)",
                "Indoor residual spraying (IRS)",
                "Repellents containing DEET applied to exposed skin"
            ],
            "general_precautions": [
                "Obtain urgent diagnostic blood smear or rapid antigen test (RDT) immediately upon developing fever in an endemic zone",
                "Complete full course of artemisinin-based combination therapies (ACT) if prescribed",
                "Maintain hydration and electrolyte balance"
            ],
            "when_to_seek_care": "Any fever occurring during or after travel to a malaria-endemic region is a medical emergency requiring same-day blood testing.",
            "reliable_sources": [
                {"title": "WHO World Malaria Report (2024)", "organization": "World Health Organization", "url": "https://www.who.int/news-room/fact-sheets/detail/malaria", "year": "2024"},
                {"title": "CDC Malaria Treatment Guidelines", "organization": "CDC", "url": "https://www.cdc.gov/malaria/php/guidance/treatment.html", "year": "2024"}
            ]
        },
        {
            "id": "dis_typhoid",
            "disease_name": "Typhoid",
            "icd_11_code": "1A00",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "Moderate to Severe (risk of intestinal perforation)",
            "affected_population": "Individuals in low-sanitation settings, travelers to South Asia, Southeast Asia, and parts of Africa.",
            "symptoms": ["high_fever", "headache", "abdominal_pain", "constipation", "diarrhoea", "chills", "fatigue", "loss_of_appetite"],
            "common_symptoms": ["Step-ladder rising fever reaching 103-104°F", "Diffuse abdominal discomfort and tenderness", "Coated white tongue", "Weakness and profound fatigue"],
            "less_common_symptoms": ["Rose spots on chest/abdomen (faint salmon-colored macules)", "Hepatosplenomegaly", "Relative bradycardia (Faget's sign)", "Dry cough"],
            "causes": "Salmonella enterica serotype Typhi or Paratyphi bacteria, transmitted via the fecal-oral route through contaminated drinking water or food.",
            "risk_factors": ["Drinking unpasteurized, unboiled, or unchlorinated municipal water", "Consuming uncooked street foods or raw produce", "Lack of proper hand hygiene"],
            "emergency_symptoms": [
                "Sudden acute severe abdominal pain with rigidity (intestinal perforation)",
                "Gastrointestinal hemorrhage (melena or bright red blood in stool)",
                "Severe delirium, apathy, or typhoid encephalopathy"
            ],
            "prevention": [
                "Typhoid conjugate vaccine (TCV) before traveling",
                "Boil, filter, or chlorinate all drinking water",
                "Eat thoroughly cooked piping-hot foods",
                "Frequent handwashing with soap and running water"
            ],
            "general_precautions": [
                "Follow a high-calorie, easily digestible bland diet (boiled rice, clear broths, bananas)",
                "Strict isolation of food utensils until cleared by stool culture",
                "Complete the prescribed antibiotic course in full to prevent chronic carrier state"
            ],
            "when_to_seek_care": "Consult a healthcare provider for any sustained fever (> 3-4 days) accompanied by abdominal tenderness, severe lethargy, or headache.",
            "reliable_sources": [
                {"title": "WHO Typhoid Vaccines & Surveillance Fact Sheet", "organization": "World Health Organization", "url": "https://www.who.int/news-room/fact-sheets/detail/typhoid", "year": "2024"},
                {"title": "CDC Typhoid Fever Information", "organization": "CDC", "url": "https://www.cdc.gov/typhoid-fever/about/index.html", "year": "2024"}
            ]
        },
        {
            "id": "dis_fungal_infection",
            "disease_name": "Fungal infection",
            "icd_11_code": "1F28",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "Mild to Moderate (Superficial mycosis)",
            "affected_population": "People in humid climates, athletes, individuals with diabetes, or frequent excessive sweating.",
            "symptoms": ["itching", "skin_rash", "nodal_skin_eruptions", "dischromic__patches"],
            "common_symptoms": ["Intense localized pruritus/itching", "Annular erythematous rash with raised active borders (ringworm)", "Discolored hypo- or hyperpigmented patches (tinea versicolor)"],
            "less_common_symptoms": ["Scaling skin fissures", "Macerated interdigital skin", "Follicular pustules"],
            "causes": "Superficial dermatophyte fungi (Trichophyton, Microsporum, Epidermophyton) or yeasts (Candida, Malassezia) colonizing keratinized tissue.",
            "risk_factors": ["High humidity and prolonged sweat exposure", "Occlusive footwear and synthetic clothing", "Sharing towels, gym mats, or clothing", "Diabetes mellitus"],
            "emergency_symptoms": [
                "Spreading intense erythema, local heat, and fever (secondary bacterial cellulitis)",
                "Purulent lymphangitis",
                "Extensive ulceration in immunocompromised patients"
            ],
            "prevention": [
                "Keep skin folds, groin, and feet clean and thoroughly dry",
                "Wear breathable 100% cotton garments",
                "Never share personal grooming items, towels, or shoes",
                "Use antifungal dusting powder in sweat-prone body folds"
            ],
            "general_precautions": [
                "Wash athletic clothes after each use in hot water",
                "Continue topical antifungal cream for 1-2 weeks after visual rash clearance",
                "Avoid scratching to prevent secondary staphylococcal infection"
            ],
            "when_to_seek_care": "Consult a dermatologist if lesions spread rapidly, fail to respond after 14 days of topical therapy, or show signs of bacterial infection (pus, warmth, throbbing pain).",
            "reliable_sources": [
                {"title": "CDC Fungal Diseases Overview", "organization": "CDC", "url": "https://www.cdc.gov/fungal-infections/about/index.html", "year": "2024"},
                {"title": "NHS Ringworm & Fungal Skin Infections", "organization": "National Health Service UK", "url": "https://www.nhs.uk/conditions/ringworm/", "year": "2024"}
            ]
        },
        {
            "id": "dis_pneumonia",
            "disease_name": "Pneumonia",
            "icd_11_code": "CA40",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "Moderate to Life-Threatening",
            "affected_population": "Infants, older adults (age 65+), smokers, and patients with chronic lung disease.",
            "symptoms": ["cough", "high_fever", "breathlessness", "chest_pain", "chills", "fatigue", "fast_heart_rate"],
            "common_symptoms": ["Productive cough with purulent or rusty sputum", "Pleuritic chest pain (sharp, worsens with deep breath)", "Fever, shaking chills", "Dyspnea / shortness of breath"],
            "less_common_symptoms": ["Confusion or altered mental status (frequent in elderly)", "Cyanosis of lips or nail beds", "Excessive sweating", "Nausea or vomiting"],
            "causes": "Infection of pulmonary parenchyma by bacteria (Streptococcus pneumoniae, Mycoplasma), viruses (RSV, Influenza, SARS-CoV-2), or fungi.",
            "risk_factors": ["Age over 65 or under 2", "Smoking or chronic COPD/asthma", "Recent viral upper respiratory infection", "Immunocompromised state"],
            "emergency_symptoms": [
                "Severe respiratory distress (inability to speak full phrases)",
                "Cyanosis (bluish discoloration of lips, tongue, or fingertips)",
                "Hypoxemia (pulse oximetry SpO2 < 92%)",
                "Confusion or delirium in older adults",
                "Hemoptysis (coughing up substantial blood)"
            ],
            "prevention": [
                "Pneumococcal conjugate (PCV) and polysaccharide (PPSV) vaccination",
                "Annual seasonal influenza and COVID-19 vaccination",
                "Smoking cessation",
                "Regular hand hygiene and oral dental hygiene"
            ],
            "general_precautions": [
                "Complete full prescribed course of antibiotics if bacterial",
                "Use a humidifier and practice incentive spirometry deep breathing",
                "Maintain adequate fluid intake to thin bronchial secretions"
            ],
            "when_to_seek_care": "Seek emergency medical care for any fever accompanied by chest pain on breathing, shortness of breath, or SpO2 < 93%.",
            "reliable_sources": [
                {"title": "WHO Pneumonia Fact Sheet (2024)", "organization": "World Health Organization", "url": "https://www.who.int/news-room/fact-sheets/detail/pneumonia", "year": "2024"},
                {"title": "MedlinePlus Pneumonia Guide", "organization": "National Library of Medicine / NIH", "url": "https://medlineplus.gov/pneumonia.html", "year": "2024"}
            ]
        },
        {
            "id": "dis_common_cold",
            "disease_name": "Common Cold",
            "icd_11_code": "CA00",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "Mild (Self-limiting)",
            "affected_population": "General population; children have 6-8 episodes per year on average.",
            "symptoms": ["continuous_sneezing", "cough", "fatigue", "chills", "headache", "throat_irritation", "congestion", "runny_nose", "sinus_pressure"],
            "common_symptoms": ["Rhinorrhea (runny nose) and nasal congestion", "Sore, scratchy throat", "Sneezing fits", "Mild headache and malaise"],
            "less_common_symptoms": ["Low-grade fever (uncommon in adults, more common in children)", "Mild dry cough", "Watery eyes", "Loss of taste and smell"],
            "causes": "Over 200 respiratory virus subtypes, predominantly human rhinoviruses (30-50%), followed by endemic coronaviruses, adenoviruses, and enteroviruses.",
            "risk_factors": ["Cold weather seasons / crowded indoor spaces", "Exposure to young children in daycare", "Stress and sleep deprivation"],
            "emergency_symptoms": [
                "High fever persisting beyond 3 days",
                "Inability to breathe easily or wheezing",
                "Severe localized sinus pain or earache (secondary bacterial infection)",
                "Chest pain or stiff neck"
            ],
            "prevention": [
                "Frequent handwashing with soap for 20 seconds",
                "Avoid touching eyes, nose, and mouth with unwashed hands",
                "Disinfect frequently touched surfaces",
                "Distance from actively coughing or sneezing individuals"
            ],
            "general_precautions": [
                "Rest and maintain generous hydration with warm fluids and teas",
                "Saline nasal irrigation to clear congestion",
                "Do NOT use antibiotics (antibiotics are ineffective against viral colds)",
                "Use honey for cough in individuals older than 1 year"
            ],
            "when_to_seek_care": "Consult a doctor if symptoms worsen after day 7-10, fever exceeds 101.5°F, or severe facial/ear pain develops.",
            "reliable_sources": [
                {"title": "CDC Common Cold Information", "organization": "CDC", "url": "https://www.cdc.gov/common-cold/about/index.html", "year": "2024"},
                {"title": "NHS Common Cold Advice", "organization": "National Health Service UK", "url": "https://www.nhs.uk/conditions/common-cold/", "year": "2024"}
            ]
        },
        {
            "id": "dis_asthma",
            "disease_name": "Bronchial Asthma",
            "icd_11_code": "CA23",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "Chronic Variable to Severe Exacerbation (Status Asthmaticus)",
            "affected_population": "Over 260 million people globally; often begins in childhood.",
            "symptoms": ["cough", "breathlessness", "fatigue", "high_fever", "family_history", "mucoid_sputum"],
            "common_symptoms": ["Expiratory wheezing (whistling sound on exhaling)", "Shortness of breath / dyspnea", "Chest tightness", "Nocturnal or early-morning coughing"],
            "less_common_symptoms": ["Mucoid viscous sputum", "Fatigue from poor sleep", "Anxiety during breathing attacks"],
            "causes": "Chronic airway inflammation with bronchial hyperresponsiveness and reversible airflow limitation triggered by allergens, exercise, cold air, or viral infections.",
            "risk_factors": ["Family history / atopy (eczema, allergic rhinitis)", "Childhood viral respiratory infections", "Exposure to tobacco smoke, air pollution, or occupational dusts"],
            "emergency_symptoms": [
                "Severe breathlessness unresponsive to rapid-acting rescue inhaler (albuterol)",
                "Inability to speak in full sentences without pausing for breath",
                "Cyanosis of lips or nails",
                "Supraclavicular and intercostal chest retractions",
                "Silent chest (absence of wheezing due to severe airflow obstruction)"
            ],
            "prevention": [
                "Identify and minimize exposure to specific triggers (dust mites, pet dander, mold)",
                "Daily adherence to prescribed inhaled corticosteroids (ICS) controller therapy",
                "Annual flu and pneumococcal vaccination",
                "Avoid tobacco smoke and vaping entirely"
            ],
            "general_precautions": [
                "Always carry a prescribed fast-acting bronchodilator rescue inhaler",
                "Monitor peak expiratory flow (PEF) using a personal meter",
                "Follow a written Asthma Action Plan agreed upon with your pulmonologist"
            ],
            "when_to_seek_care": "Seek emergency medical care immediately if rescue inhaler provides no relief within 15 minutes, or if breathing rate is dangerously fast.",
            "reliable_sources": [
                {"title": "GINA Global Strategy for Asthma Management (2024)", "organization": "Global Initiative for Asthma", "url": "https://ginasthma.org/", "year": "2024"},
                {"title": "WHO Asthma Fact Sheet", "organization": "World Health Organization", "url": "https://www.who.int/news-room/fact-sheets/detail/asthma", "year": "2024"}
            ]
        },
        {
            "id": "dis_diabetes",
            "disease_name": "Diabetes",
            "icd_11_code": "5A10",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "Chronic Systemic Metabolic Disease",
            "affected_population": "Over 500 million adults worldwide; increasing in young adults and adolescents.",
            "symptoms": ["fatigue", "weight_loss", "restlessness", "lethargy", "irregular_sugar_level", "blurred_and_distorted_vision", "excessive_hunger", "increased_appetite"],
            "common_symptoms": ["Polyuria (frequent urination, especially at night)", "Polydipsia (excessive thirst)", "Polyphagia (constant hunger)", "Unexplained weight loss", "Chronic fatigue"],
            "less_common_symptoms": ["Blurred vision", "Slow-healing cuts or sores", "Frequent fungal/yeast infections", "Tingling or numbness in feet/hands (diabetic neuropathy)"],
            "causes": "Type 1: Autoimmune destruction of pancreatic beta cells causing absolute insulin deficiency. Type 2: Progressive peripheral insulin resistance combined with secretory defect.",
            "risk_factors": ["Overweight / obesity (BMI >= 25)", "Physical inactivity", "First-degree relative with diabetes", "Hypertension and dyslipidemia"],
            "emergency_symptoms": [
                "Diabetic Ketoacidosis (DKA): fruity breath odor, nausea, vomiting, Kussmaul rapid deep breathing, confusion",
                "Hyperosmolar Hyperglycemic State (HHS): severe dehydration, confusion, blood glucose > 600 mg/dL",
                "Severe Hypoglycemia: shakiness, sweating, confusion, seizure, or loss of consciousness (glucose < 54 mg/dL)"
            ],
            "prevention": [
                "Maintain healthy body weight through balanced calorie management",
                "150 minutes of moderate aerobic exercise weekly",
                "Diet rich in whole grains, dietary fiber, vegetables, and lean proteins",
                "Routine screening (HbA1c or fasting plasma glucose) starting at age 35"
            ],
            "general_precautions": [
                "Regular daily blood glucose monitoring if prescribed",
                "Annual comprehensive dilated eye exam and podiatry foot inspection",
                "Keep fast-acting glucose tablets or juice available for hypoglycemia episodes"
            ],
            "when_to_seek_care": "Schedule routine medical laboratory checks (HbA1c, microalbuminuria, lipid panel) every 3-6 months with your primary care physician.",
            "reliable_sources": [
                {"title": "American Diabetes Association Standards of Care (2024/2025)", "organization": "ADA", "url": "https://diabetesjournals.org/care/issue/47/Supplement_1", "year": "2024"},
                {"title": "WHO Diabetes Fact Sheet", "organization": "World Health Organization", "url": "https://www.who.int/news-room/fact-sheets/detail/diabetes", "year": "2024"}
            ]
        },
        {
            "id": "dis_hypertension",
            "disease_name": "Hypertension",
            "icd_11_code": "BA00",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "Chronic Vascular Condition (High cardiovascular risk)",
            "affected_population": "Estimated 1.28 billion adults aged 30-79 years worldwide; highest in low- and middle-income nations.",
            "symptoms": ["headache", "chest_pain", "dizziness", "loss_of_balance", "lack_of_concentration"],
            "common_symptoms": ["Often asymptomatic ('silent killer')", "Morning occipital headaches in severe elevation", "Dizziness or lightheadedness", "Mild epistaxis (nosebleeds)"],
            "less_common_symptoms": ["Visual changes or blurred vision", "Tinnitus (ringing in ears)", "Shortness of breath on exertion", "Chest discomfort"],
            "causes": "Primary/Essential (90-95%): complex polygenic and lifestyle interplay. Secondary (5-10%): renovascular disease, primary aldosteronism, obstructive sleep apnea, pheochromocytoma.",
            "risk_factors": ["High dietary sodium intake (> 2g/day)", "Physical inactivity", "Tobacco and alcohol use", "Obesity, older age, and family history"],
            "emergency_symptoms": [
                "Hypertensive Crisis: Blood pressure > 180/120 mmHg accompanied by end-organ damage",
                "Severe intractable chest pain (suspected aortic dissection or myocardial infarction)",
                "Sudden neurological deficits (facial droop, weakness, dysarthria - acute stroke)",
                "Severe dyspnea and pink frothy sputum (acute pulmonary edema)"
            ],
            "prevention": [
                "Reduce dietary salt intake to under 5 grams (approx. 1 teaspoon) per day",
                "Adopt the DASH (Dietary Approaches to Stop Hypertension) dietary pattern",
                "Maintain physical activity: 30 minutes daily moderate exercise",
                "Limit alcohol consumption and eliminate tobacco completely"
            ],
            "general_precautions": [
                "Monitor home blood pressure with a validated upper-arm automated cuff",
                "Take prescribed antihypertensive medications daily without skipping",
                "Manage psychological stress through mindfulness, adequate sleep, and exercise"
            ],
            "when_to_seek_care": "Seek emergency medical services if blood pressure exceeds 180/120 with headache, chest pressure, or vision changes.",
            "reliable_sources": [
                {"title": "WHO Guideline on Pharmacological Treatment of Hypertension (2024)", "organization": "World Health Organization", "url": "https://www.who.int/publications/i/item/9789240033986", "year": "2024"},
                {"title": "AHA/ACC High Blood Pressure Guidelines", "organization": "American Heart Association", "url": "https://www.heart.org/en/health-topics/high-blood-pressure", "year": "2024"}
            ]
        },
        {
            "id": "dis_migraine",
            "disease_name": "Migraine",
            "icd_11_code": "8A80",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "Moderate to Severe Disabling Neurovascular Disease",
            "affected_population": "Over 1 billion people worldwide; 3 times more prevalent in women.",
            "symptoms": ["headache", "acidity", "indigestion", "blurred_and_distorted_vision", "excessive_hunger", "stiff_neck", "depression", "irritability", "visual_disturbances"],
            "common_symptoms": ["Unilateral throbbing or pulsating headache", "Photophobia (light sensitivity)", "Phonophobia (sound sensitivity)", "Nausea and occasional vomiting"],
            "less_common_symptoms": ["Aura (visual scintillating scotomas, zigzag lines, sensory tingling)", "Allodynia (scalp tenderness)", "Neck stiffness", "Food cravings"],
            "causes": "Primary neurovascular disorder involving trigeminovascular system activation, cortical spreading depression, and release of vasoactive neuropeptides (CGRP).",
            "risk_factors": ["Genetic susceptibility", "Hormonal fluctuations (estrogen drops)", "Irregular sleep, skipping meals, dehydration", "Sensory triggers (bright lights, strong odors, weather shifts)"],
            "emergency_symptoms": [
                "Sudden thunderclap headache reaching maximum severity within 1 minute",
                "Headache accompanied by persistent focal neurological weakness or fever",
                "New headache onset after age 50",
                "Headache worsening progressively over days with postural changes"
            ],
            "prevention": [
                "Consistent daily sleep and wake schedule",
                "Regular meals and adequate daily hydration (2-3 liters)",
                "Identify and avoid specific dietary triggers (aged cheeses, nitrates, aspartame, alcohol)",
                "Preventive pharmacological therapy (CGRP antagonists, beta-blockers) if frequent"
            ],
            "general_precautions": [
                "Rest in a quiet, dark, cool room during an acute attack",
                "Apply cold compresses to forehead or back of neck",
                "Take acute abortive therapy (triptans, gepants, NSAIDs) at earliest attack onset"
            ],
            "when_to_seek_care": "Consult a neurologist for frequent headaches (> 4 per month) or any change in headache pattern.",
            "reliable_sources": [
                {"title": "American Headache Society Guidelines (2024)", "organization": "AHS", "url": "https://headachejournal.onlinelibrary.wiley.com/", "year": "2024"},
                {"title": "NHS Migraine Overview", "organization": "National Health Service UK", "url": "https://www.nhs.uk/conditions/migraine/", "year": "2024"}
            ]
        },
        {
            "id": "dis_gerd",
            "disease_name": "GERD",
            "icd_11_code": "DA22",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "Mild to Chronic Mucosal Complication (Barrett's esophagus)",
            "affected_population": "20-30% of adults in Western populations; rising globally.",
            "symptoms": ["stomach_pain", "acidity", "ulcers_on_tongue", "vomiting", "cough", "chest_pain"],
            "common_symptoms": ["Pyrosis (retrosternal burning heartburn)", "Acid regurgitation of sour or bitter fluid", "Upper abdominal fullness and epigastric discomfort"],
            "less_common_symptoms": ["Chronic dry cough", "Globus sensation (feeling of lump in throat)", "Hoarseness or laryngitis", "Dental enamel erosion"],
            "causes": "Transient lower esophageal sphincter (LES) relaxations, hiatal hernia, delayed gastric emptying, and impaired esophageal clearance.",
            "risk_factors": ["Obesity and abdominal adiposity", "Pregnancy", "Smoking and alcohol intake", "Eating large heavy meals shortly before reclining"],
            "emergency_symptoms": [
                "Dysphagia (difficulty swallowing or food getting stuck)",
                "Odynophagia (painful swallowing)",
                "Hematemesis (vomiting blood or coffee-ground material)",
                "Melena (black tarry foul-smelling stools)",
                "Unintentional significant weight loss"
            ],
            "prevention": [
                "Maintain healthy body weight to decrease intra-abdominal pressure",
                "Elevate head of bed by 6-8 inches (avoid extra pillows that bend neck)",
                "Wait at least 3 hours after eating before lying down or sleeping",
                "Avoid trigger foods (citrus, tomatoes, chocolate, caffeine, mint, carbonated drinks)"
            ],
            "general_precautions": [
                "Eat smaller, more frequent meals rather than large feasts",
                "Avoid tight clothing that constricts the abdomen",
                "Use antacids or acid-suppressing medication (PPIs, H2 blockers) under medical guidance"
            ],
            "when_to_seek_care": "Consult a gastroenterologist for heartburn occurring more than twice weekly, difficulty swallowing, or nocturnal acid aspiration.",
            "reliable_sources": [
                {"title": "ACG Clinical Guideline for Diagnosis and Management of GERD (2024)", "organization": "American College of Gastroenterology", "url": "https://gi.org/guidelines/", "year": "2024"},
                {"title": "MedlinePlus GERD Guide", "organization": "National Library of Medicine", "url": "https://medlineplus.gov/gerd.html", "year": "2024"}
            ]
        },
        {
            "id": "dis_tuberculosis",
            "disease_name": "Tuberculosis",
            "icd_11_code": "1B10",
            "category": "disease",
            "is_ml_supported": True,
            "knowledge_tier": "ml_supported",
            "severity": "High (Major global infectious pathogen)",
            "affected_population": "10 million cases annually worldwide; higher in immunocompromised individuals.",
            "symptoms": ["cough", "high_fever", "breathlessness", "sweating", "loss_of_appetite", "weight_loss", "fatigue", "phlegm", "blood_in_sputum"],
            "common_symptoms": ["Persistent productive cough lasting > 3 weeks", "Hemoptysis (coughing up blood or blood-streaked sputum)", "Drenching night sweats", "Low-grade evening fever", "Weight loss"],
            "less_common_symptoms": ["Pleuritic chest pain", "Fatigue and lethargy", "Loss of appetite and anorexia"],
            "causes": "Mycobacterium tuberculosis transmitted via microscopic aerosol droplets generated when a person with active pulmonary TB coughs or sneezes.",
            "risk_factors": ["HIV co-infection", "Malnutrition and poverty", "Close contact with active TB cases", "Diabetes and smoking"],
            "emergency_symptoms": [
                "Massive hemoptysis (> 200-500 mL of blood in 24 hours)",
                "Acute respiratory failure",
                "Tension pneumothorax"
            ],
            "prevention": [
                "Bacille Calmette-Guérin (BCG) vaccination in high-burden countries",
                "Adequate room ventilation, airflow, and UV germicidal irradiation",
                "Screening of close contacts and treatment of latent TB infection (LTBI)"
            ],
            "general_precautions": [
                "Strict adherence to completing full 6-month antimycobacterial therapy (rifampicin, isoniazid, pyrazinamide, ethambutol)",
                "Wear N95/FFP2 respirator masks while infectious",
                "Cover mouth and nose completely with tissue when coughing"
            ],
            "when_to_seek_care": "Any persistent cough lasting longer than 3 weeks, especially with night sweats, fever, or hemoptysis, warrants immediate clinical sputum evaluation and chest X-ray.",
            "reliable_sources": [
                {"title": "WHO Global Tuberculosis Report (2024)", "organization": "World Health Organization", "url": "https://www.who.int/teams/global-tuberculosis-programme/tb-reports", "year": "2024"},
                {"title": "CDC TB Diagnosis & Treatment", "organization": "CDC", "url": "https://www.cdc.gov/tb/topic/treatment/index.html", "year": "2024"}
            ]
        },

        # ======================================================
        # RAG KNOWLEDGE-BASE ONLY CONDITIONS (Not in 41 ML Classes)
        # ======================================================
        {
            "id": "dis_covid19",
            "disease_name": "COVID-19",
            "icd_11_code": "RA01",
            "category": "disease",
            "is_ml_supported": False,
            "knowledge_tier": "rag_knowledge_base",
            "severity": "Mild Upper Respiratory to Severe Acute Respiratory Distress (ARDS)",
            "affected_population": "Global population; higher severity in older adults (65+) and those with cardiovascular/metabolic co-morbidities.",
            "symptoms": ["fever", "cough", "fatigue", "loss_of_taste", "loss_of_smell", "sore_throat", "shortness_of_breath", "body_aches"],
            "common_symptoms": ["Fever or chills", "Dry or productive cough", "Fatigue and profound lethargy", "Sore throat and nasal congestion", "Loss of taste (ageusia) or smell (anosmia)"],
            "less_common_symptoms": ["Diarrhea, nausea, vomiting", "Conjunctivitis / pink eye", "Skin rashes or 'COVID toes'", "Cognitive fog"],
            "causes": "Severe acute respiratory syndrome coronavirus 2 (SARS-CoV-2), a positive-sense single-stranded RNA betacoronavirus transmitted through respiratory droplets and aerosols.",
            "risk_factors": ["Age over 65", "Underlying conditions (hypertension, diabetes, obesity, chronic lung disease)", "Immunosuppression"],
            "emergency_symptoms": [
                "Severe difficulty breathing or gasping for air",
                "Persistent pain, heaviness, or pressure in the chest",
                "New confusion, disorientation, or difficulty waking up",
                "Pale, gray, or blue-colored skin, lips, or nail beds (hypoxia)",
                "Oxygen saturation on pulse oximeter SpO2 < 92%"
            ],
            "prevention": [
                "Stay up-to-date with current seasonal updated COVID-19 vaccines",
                "Wear well-fitting N95/KN95 masks in crowded indoor settings",
                "Improve indoor air ventilation (HEPA filters, opening windows)",
                "Isolate when symptomatic and perform rapid antigen testing"
            ],
            "general_precautions": [
                "High-risk patients should consult a physician for early oral antiviral therapy (nirmatrelvir-ritonavir / Paxlovid) within 5 days of onset",
                "Rest thoroughly, stay hydrated, and monitor temperature and pulse oximetry",
                "Avoid close physical contact with vulnerable high-risk family members while testing positive"
            ],
            "when_to_seek_care": "Seek emergency medical care immediately if experiencing shortness of breath, SpO2 below 94%, chest pressure, or confusion.",
            "reliable_sources": [
                {"title": "WHO Coronavirus Disease (COVID-19) Clinical Management (2024)", "organization": "World Health Organization", "url": "https://www.who.int/health-topics/coronavirus", "year": "2024"},
                {"title": "CDC COVID-19 Clinical Care & Guidance (2024/2025)", "organization": "CDC", "url": "https://www.cdc.gov/covid/hcp/clinical-care/index.html", "year": "2024"}
            ]
        },
        {
            "id": "dis_influenza",
            "disease_name": "Influenza (Flu)",
            "icd_11_code": "1F00",
            "category": "disease",
            "is_ml_supported": False,
            "knowledge_tier": "rag_knowledge_base",
            "severity": "Moderate to Severe (risk of primary viral or secondary bacterial pneumonia)",
            "affected_population": "All ages; severe outcomes most frequent in infants, older adults, and pregnant women.",
            "symptoms": ["high_fever", "chills", "cough", "sore_throat", "runny_nose", "muscle_aches", "fatigue", "headache"],
            "common_symptoms": ["Abrupt onset of high fever (101-104°F)", "Severe generalized myalgia / body aches", "Prostrating fatigue and weakness", "Dry hacking cough", "Sore throat and headache"],
            "less_common_symptoms": ["Vomiting and diarrhea (more common in young children)", "Burning sensation behind sternum", "Photophobia"],
            "causes": "Influenza A and B viruses, enveloped negative-sense single-stranded RNA orthomyxoviruses with hemagglutinin and neuraminidase glycoproteins.",
            "risk_factors": ["Young age (< 2) or older age (>= 65)", "Pregnancy and postpartum period", "Chronic medical conditions (asthma, heart disease, diabetes)"],
            "emergency_symptoms": [
                "Shortness of breath, tachypnea, or chest pain",
                "Dizziness, confusion, or inability to arouse",
                "Fever that improves then rebounds with a worse cough and purulent phlegm",
                "Extreme muscle pain (inability to walk)",
                "Lack of urination / severe dehydration"
            ],
            "prevention": [
                "Annual seasonal influenza vaccination (formulated annually against prevailing strains)",
                "Frequent handwashing with soap and water or alcohol rub",
                "Respiratory etiquette: coughing into elbow or tissue",
                "Avoiding contact with actively infected individuals"
            ],
            "general_precautions": [
                "Rest at home to prevent workplace or school transmission",
                "High-risk individuals should receive prescription neuraminidase inhibitors (oseltamivir) initiated within 48 hours of onset",
                "Drink plenty of fluids and use fever-reducing medications safely"
            ],
            "when_to_seek_care": "Consult a healthcare provider immediately if high-risk, or if experiencing breathing difficulty, chest pain, or a recurring high fever.",
            "reliable_sources": [
                {"title": "CDC Influenza Information for Healthcare Professionals (2024/2025)", "organization": "CDC", "url": "https://www.cdc.gov/flu/professionals/index.htm", "year": "2024"},
                {"title": "WHO Seasonal Influenza Fact Sheet (2024)", "organization": "World Health Organization", "url": "https://www.who.int/news-room/fact-sheets/detail/influenza-(seasonal)", "year": "2024"}
            ]
        },
        {
            "id": "dis_heart_attack",
            "disease_name": "Myocardial Infarction (Heart Attack)",
            "icd_11_code": "BA41",
            "category": "disease",
            "is_ml_supported": False,
            "knowledge_tier": "rag_knowledge_base",
            "severity": "CRITICAL EMERGENCY",
            "affected_population": "Adults, especially men over 45 and women over 55; increasing in young adults with metabolic syndrome.",
            "symptoms": ["chest_pain", "shortness_of_breath", "pain_radiating_to_arm_or_jaw", "cold_sweats", "nausea", "lightheadedness"],
            "common_symptoms": ["Crushing, squeezing retrosternal chest pain or tightness", "Radiation of pain to left arm, neck, jaw, back, or epigastrium", "Shortness of breath / dyspnea", "Cold diaphoresis (profuse sweating)"],
            "less_common_symptoms": ["Atypical presentation in women/diabetics: unexplained fatigue, nausea, epigastric heartburn, indigestion sensation", "Lightheadedness or syncope"],
            "causes": "Acute coronary thrombosis caused by plaque rupture or erosion in an epicardial coronary artery, resulting in transmural myocardial ischemia and necrosis.",
            "risk_factors": ["Tobacco smoking", "Hypertension", "Dyslipidemia / high LDL cholesterol", "Diabetes mellitus", "Obesity and sedentary lifestyle", "Family history"],
            "emergency_symptoms": [
                "Crushing chest pressure or heaviness lasting > 5 minutes",
                "Pain radiating to left shoulder, arm, neck, or jaw",
                "Chest discomfort accompanied by shortness of breath, nausea, and cold sweat",
                "Sudden collapse or cardiac arrest"
            ],
            "prevention": [
                "Control cardiovascular risk factors (blood pressure < 130/80, LDL < 70 mg/dL)",
                "Quit smoking and avoid secondhand smoke",
                "Adopt Mediterranean heart-healthy dietary pattern",
                "Regular moderate physical activity: 150 minutes per week"
            ],
            "general_precautions": [
                "THIS IS A MEDICAL EMERGENCY - NEVER DELAY CARE FOR AUTOMATED CHECKERS",
                "Call emergency medical services (911/112/999) immediately",
                "Chew non-enteric coated aspirin (325 mg) if advised by emergency operator and not allergic",
                "Rest quietly in a semi-upright position while awaiting paramedic arrival"
            ],
            "when_to_seek_care": "IMMEDIATELY. Every minute of delay ('time is muscle') increases permanent cardiac tissue death.",
            "reliable_sources": [
                {"title": "AHA/ACC Clinical Guidelines for Acute Coronary Syndromes (2024)", "organization": "American Heart Association", "url": "https://www.ahajournals.org/doi/10.1161/CIR.0000000000001150", "year": "2024"},
                {"title": "NIH / NHLBI Heart Attack Guide", "organization": "National Institutes of Health", "url": "https://www.nhlbi.nih.gov/health/heart-attack", "year": "2024"}
            ]
        },
        {
            "id": "dis_stroke_rag",
            "disease_name": "Stroke (Cerebrovascular Accident)",
            "icd_11_code": "8B20",
            "category": "disease",
            "is_ml_supported": False,
            "knowledge_tier": "rag_knowledge_base",
            "severity": "CRITICAL EMERGENCY",
            "affected_population": "Over 12 million new strokes annually worldwide; leading cause of long-term disability.",
            "symptoms": ["facial_droop", "arm_weakness", "slurred_speech", "sudden_confusion", "vision_loss", "dizziness"],
            "common_symptoms": ["Sudden unilateral facial drooping or uneven smile", "Sudden unilateral arm or leg weakness / numbness", "Sudden slurred, garbled, or incomprehensible speech (aphasia/dysarthria)"],
            "less_common_symptoms": ["Sudden loss of balance, ataxia, or severe vertigo", "Sudden vision loss or diplopia in one or both eyes", "Sudden explosive thunderclap headache"],
            "causes": "Ischemic stroke (87%): thromboembolic arterial occlusion. Hemorrhagic stroke (13%): intracerebral or subarachnoid blood vessel rupture.",
            "risk_factors": ["Hypertension (single greatest treatable risk factor)", "Atrial fibrillation (cardioembolic risk)", "Diabetes, smoking, carotid stenosis"],
            "emergency_symptoms": [
                "B - Balance: sudden loss of balance or coordination",
                "E - Eyes: sudden loss of vision in one or both eyes",
                "F - Face: facial drooping or asymmetry",
                "A - Arms: arm weakness, numbness, or drift",
                "S - Speech: slurred speech, inability to speak or comprehend",
                "T - Time: Call emergency services immediately. Note exact time last known normal."
            ],
            "prevention": [
                "Strict blood pressure management",
                "Anticoagulation for non-valvular atrial fibrillation under cardiology guidance",
                "Smoking cessation and cholesterol control with statins",
                "Regular exercise and balanced low-sodium diet"
            ],
            "general_precautions": [
                "CALL EMERGENCY SERVICES IMMEDIATELY - DO NOT DRIVE TO HOSPITAL",
                "Do NOT give aspirin (if the stroke is hemorrhagic, aspirin can be fatal)",
                "Do NOT give food or liquids (swallowing reflexes may be paralyzed, causing aspiration)",
                "Keep patient lying flat on side with head slightly elevated if vomiting"
            ],
            "when_to_seek_care": "IMMEDIATELY. Thrombolytic therapy (tPA/TNK) must be administered within a strict 4.5-hour therapeutic window.",
            "reliable_sources": [
                {"title": "American Stroke Association Stroke Guidelines (2024)", "organization": "American Stroke Association", "url": "https://www.stroke.org/", "year": "2024"},
                {"title": "WHO Stroke Prevention & Care Guidance", "organization": "World Health Organization", "url": "https://www.who.int/news-room/fact-sheets/detail/stroke", "year": "2024"}
            ]
        },
        {
            "id": "dis_appendicitis",
            "disease_name": "Acute Appendicitis",
            "icd_11_code": "DB30",
            "category": "disease",
            "is_ml_supported": False,
            "knowledge_tier": "rag_knowledge_base",
            "severity": "Acute Surgical Emergency",
            "affected_population": "Most common between ages 10 and 30; lifetime risk approx. 7-8%.",
            "symptoms": ["abdominal_pain", "right_lower_quadrant_pain", "nausea", "vomiting", "low_grade_fever", "loss_of_appetite"],
            "common_symptoms": ["Periumbilical dull ache that migrates to McBurney's point (right lower quadrant)", "Sharp, localized right lower quadrant abdominal pain worsening with movement", "Anorexia (loss of appetite), nausea, and vomiting", "Low-grade fever"],
            "less_common_symptoms": ["Constipation or diarrhea", "Abdominal bloating", "Rebound tenderness and guarding"],
            "causes": "Obstruction of the appendiceal lumen by a fecalith, lymphoid follicular hyperplasia, or foreign body, causing luminal hypertension, ischemia, and bacterial overgrowth.",
            "risk_factors": ["Low dietary fiber intake", "Age 10-30 years", "Family history of appendicitis"],
            "emergency_symptoms": [
                "Sudden relief of pain followed by severe generalized diffuse abdominal pain (indicates appendix rupture with peritonitis)",
                "High fever and chills",
                "Board-like abdominal wall rigidity"
            ],
            "prevention": [
                "No guaranteed medical prevention; high-fiber diet rich in whole grains and fresh produce reduces fecalith risk"
            ],
            "general_precautions": [
                "Seek immediate emergency surgical evaluation",
                "Do NOT take laxatives, enemas, or heat pads (heat can trigger rupture)",
                "Remain fasting (NPO) in anticipation of emergency ultrasound/CT and surgery"
            ],
            "when_to_seek_care": "Seek urgent emergency medical care for any migrating abdominal pain settling in the lower right abdomen.",
            "reliable_sources": [
                {"title": "WSES Guidelines for Diagnosis and Treatment of Acute Appendicitis (2024)", "organization": "World Society of Emergency Surgery", "url": "https://wses.biomedcentral.com/", "year": "2024"},
                {"title": "MedlinePlus Appendicitis", "organization": "NIH National Library of Medicine", "url": "https://medlineplus.gov/ency/article/000202.htm", "year": "2024"}
            ]
        },
        {
            "id": "dis_ckd",
            "disease_name": "Chronic Kidney Disease",
            "icd_11_code": "GB61",
            "category": "disease",
            "is_ml_supported": False,
            "knowledge_tier": "rag_knowledge_base",
            "severity": "Chronic Progressive Renal Dysfunction",
            "affected_population": "Over 850 million people worldwide; 1 in 7 adults.",
            "symptoms": ["fatigue", "swelling_in_legs_and_ankles", "foamy_urine", "frequent_urination_at_night", "loss_of_appetite", "nausea"],
            "common_symptoms": ["Peripheral edema (swelling of ankles, feet, hands, face)", "Persistent fatigue and lethargy", "Nocturia (frequent night urination)", "Frothy/foamy urine (proteinuria)"],
            "less_common_symptoms": ["Pruritus / intractable itching (uremic frost)", "Metallic taste in mouth and ammonia breath", "Muscle cramps", "Unexplained anemia"],
            "causes": "Diabetic nephropathy, hypertensive nephrosclerosis, chronic glomerulonephritis, and polycystic kidney disease.",
            "risk_factors": ["Diabetes mellitus", "Chronic high blood pressure", "Cardiovascular disease", "Chronic overuse of NSAID analgesics"],
            "emergency_symptoms": [
                "Severe pulmonary edema with acute dyspnea",
                "Severe hyperkalemia (cardiac arrhythmias)",
                "Uremic pericarditis and encephalopathy"
            ],
            "prevention": [
                "Maintain optimal blood glucose control (HbA1c < 7%) in diabetes",
                "Target blood pressure < 130/80 mmHg using ACE inhibitors or ARBs",
                "Avoid nephrotoxic agents (NSAIDs like ibuprofen, aminoglycosides)",
                "Low sodium diet and smoking cessation"
            ],
            "general_precautions": [
                "Monitor estimated glomerular filtration rate (eGFR) and urine albumin-to-creatinine ratio (uACR)",
                "Manage dietary potassium, phosphorus, and protein as advised by renal dietitian"
            ],
            "when_to_seek_care": "Consult a nephrologist for persistent proteinuria, declining eGFR (< 60 mL/min/1.73m2), or worsening peripheral edema.",
            "reliable_sources": [
                {"title": "KDIGO Clinical Practice Guideline for the Evaluation and Management of CKD (2024)", "organization": "Kidney Disease: Improving Global Outcomes", "url": "https://kdigo.org/guidelines/ckd-evaluation-and-management/", "year": "2024"},
                {"title": "NIH NIDDK Chronic Kidney Disease", "organization": "National Institutes of Health", "url": "https://www.niddk.nih.gov/health-information/kidney-disease/chronic-kidney-disease-ckd", "year": "2024"}
            ]
        }
    ]

    for doc in diseases:
        path = KB_DIR / "diseases" / f"{doc['id']}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)


def create_expanded_symptoms():
    """Generates detailed clinical symptom guides."""
    symptoms = [
        {
            "id": "sym_high_fever",
            "symptom_name": "High Fever",
            "category": "symptom",
            "source": "CDC / MedlinePlus (2024)",
            "url": "https://medlineplus.gov/fever.html",
            "summary": "Fever is a regulated physiological elevation of core body temperature (>= 100.4°F or 38°C) mediated by cytokine action on the hypothalamic thermoregulatory set-point.",
            "what_it_means": (
                "High fever (> 102°F or 38.9°C) indicates that the body's immune system has initiated a systemic inflammatory response. "
                "Because fever is an umbrella constitutional response, it is completely non-specific: it occurs across viral infections "
                "(Influenza, Dengue, COVID-19, Common Cold), bacterial diseases (Typhoid, Pneumonia, Urinary Tract Infection, Sepsis), "
                "and parasitic diseases (Malaria). "
                "A single fever symptom CANNOT determine a disease without focal clinical findings (such as cough, rash, neck stiffness, or dysuria)."
            ),
            "common_causes": ["Systemic viral infections", "Bacterial respiratory or gastrointestinal infections", "Vector-borne infections (Malaria, Dengue)", "Heat exhaustion or inflammatory disorders"],
            "differential_clarifying_questions": [
                "What is the exact temperature recorded with a thermometer?",
                "How many days has the fever persisted?",
                "Do you have accompanying cough or difficulty breathing?",
                "Do you have a headache, stiff neck, or eye pain?",
                "Do you have generalized body ache or joint pain?",
                "Have you noticed any skin rash or red spots?",
                "Do you have vomiting, stomach pain, or diarrhea?"
            ],
            "home_care": ["Rest in a well-ventilated, temperate environment", "Hydrate generously with water, oral rehydration salts, broths, and juices", "Wear light, breathable clothing", "Use acetaminophen or ibuprofen under appropriate medical guidance"],
            "when_to_see_doctor": [
                "Fever lasting longer than 3 continuous days",
                "Temperature exceeding 103°F (39.4°C) in adults or 100.4°F in infants under 3 months",
                "Fever accompanied by stiff neck, mental confusion, or extreme lethargy",
                "Fever accompanied by breathing difficulty, chest pain, or a spreading rash"
            ]
        },
        {
            "id": "sym_headache",
            "symptom_name": "Headache",
            "category": "symptom",
            "source": "NIH / NINDS / American Headache Society (2024)",
            "url": "https://www.ninds.nih.gov/health-information/disorders/headache",
            "summary": "Headache (cephalalgia) is pain or discomfort arising from pain-sensitive cranial structures, vessels, or meninges.",
            "what_it_means": (
                "Headaches are classified into primary (tension-type, migraine, cluster) where the headache itself is the disorder, "
                "and secondary headaches where headache is a manifestation of systemic infection, dehydration, sinusitis, "
                "hypertension, or central nervous system pathology. Evaluating onset, location, severity, and associated symptoms is essential."
            ),
            "common_causes": ["Tension-type muscle contraction", "Migraine neurovascular activation", "Sinus pressure and viral respiratory illness", "Dehydration and eye strain", "Systemic febrile illness (Dengue, Typhoid, Malaria)"],
            "differential_clarifying_questions": [
                "Is the pain throbbing, sharp, dull, or band-like?",
                "Is it on one side or both sides of your head?",
                "Is it accompanied by nausea, vomiting, or sensitivity to light/sound?",
                "Did it start suddenly like a clap of thunder?",
                "Do you have an accompanying fever, stiff neck, or rash?"
            ],
            "when_to_see_doctor": [
                "Sudden explosive thunderclap headache reaching peak intensity in seconds (medical emergency)",
                "Headache accompanied by fever, stiff neck, confusion, seizure, or focal neurological deficits",
                "Headache following acute head trauma",
                "New persistent headache in an individual over 50 years of age"
            ]
        },
        {
            "id": "sym_chest_pain",
            "symptom_name": "Chest Pain",
            "category": "symptom",
            "source": "American Heart Association / CDC (2024)",
            "url": "https://www.cdc.gov/heart-disease/about/heart-attack-symptoms.html",
            "summary": "Chest pain is a critical cardinal symptom that requires rapid clinical evaluation to rule out life-threatening cardiopulmonary conditions.",
            "what_it_means": "Chest discomfort can originate from cardiac ischemia (myocardial infarction, angina), pulmonary emergencies (pulmonary embolism, tension pneumothorax), aortic dissection, esophageal disease (GERD), or chest wall musculoskeletal strain.",
            "common_causes": ["Acute coronary syndrome / Myocardial infarction", "Gastroesophageal reflux disease (GERD)", "Musculoskeletal costochondritis", "Pulmonary embolism or pleurisy", "Anxiety / panic disorder"],
            "when_to_see_doctor": [
                "IMMEDIATE EMERGENCY: Crushing central chest tightness or pressure",
                "Pain radiating to left shoulder, arm, neck, throat, or jaw",
                "Chest pain accompanied by shortness of breath, diaphoresis (cold sweat), nausea, or syncope"
            ]
        },
        {
            "id": "sym_vomiting_nausea",
            "symptom_name": "Nausea & Vomiting",
            "category": "symptom",
            "source": "MedlinePlus / NHS (2024)",
            "url": "https://medlineplus.gov/nauseaandvomiting.html",
            "summary": "Nausea and emesis are coordinated reflex responses mediated by the chemoreceptor trigger zone and vomiting center in the brainstem.",
            "what_it_means": "Nausea and vomiting can reflect gastrointestinal tract inflammation (gastroenteritis, food poisoning), acute surgical abdomen (appendicitis, bowel obstruction), metabolic disorders (DKA, uremia), or neurological/vestibular triggers (vertigo, migraine, raised intracranial pressure).",
            "common_causes": ["Acute viral gastroenteritis ('stomach flu')", "Foodborne illness / food poisoning", "Gastroesophageal reflux (GERD) or gastritis", "Migraine or labyrinthitis / vertigo", "Medication adverse effect"],
            "differential_clarifying_questions": [
                "How long has vomiting persisted, and can you keep fluids down?",
                "Is there accompanying abdominal pain, fever, or diarrhea?",
                "Have you noticed any blood, coffee-ground material, or green bile in vomitus?",
                "Do you have signs of dehydration (dark urine, dry mouth, dizziness on standing)?"
            ],
            "when_to_see_doctor": [
                "Inability to keep liquids down for more than 24 hours",
                "Signs of severe dehydration (dizziness, confusion, no urination for 8+ hours)",
                "Vomiting blood or coffee-ground material",
                "Severe sudden localized abdominal pain or high fever"
            ]
        }
    ]

    for doc in symptoms:
        path = KB_DIR / "symptoms" / f"{doc['id']}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)


def create_prevention_guides():
    """Generates structured public health prevention guides."""
    guides = [
        {
            "id": "prev_hand_hygiene",
            "title": "Universal Hand Hygiene & Community Infection Prevention",
            "category": "prevention",
            "source": "WHO Guidelines on Hand Hygiene in Health Care / CDC",
            "url": "https://www.who.int/campaigns/world-hand-hygiene-day",
            "summary": "Evidence-based hand hygiene practices proven to prevent gastrointestinal, respiratory, and skin infections.",
            "key_steps": [
                "Wet hands with clean running water (warm or cold), turn off tap, and apply soap.",
                "Lather backs of hands, between fingers, and under fingernails for at least 20 seconds.",
                "Rinse hands thoroughly under clean running water.",
                "Dry hands using a clean towel or air dry.",
                "Use an alcohol-based hand sanitizer (at least 60% alcohol) when soap and water are not immediately available."
            ],
            "content": "Proper hand hygiene reduces diarrheal illnesses by 23-40% and respiratory illnesses (such as colds, flu, and COVID-19) by 16-21% in community settings."
        },
        {
            "id": "prev_mosquito_borne",
            "title": "Prevention of Mosquito-Borne Arboviral & Parasitic Diseases",
            "category": "prevention",
            "source": "CDC / WHO Vector Control Guidelines (2024)",
            "url": "https://www.cdc.gov/mosquitoes/prevention/index.html",
            "summary": "Proven multi-barrier vector control strategies to protect against Dengue, Malaria, Chikungunya, and Zika.",
            "key_steps": [
                "Apply EPA-registered insect repellent containing DEET (20-30%), Picaridin, or Oil of Lemon Eucalyptus (OLE).",
                "Wear loose-fitting, permethrin-treated long-sleeved shirts and long pants.",
                "Empty, scrub, cover, or turn over any items that hold standing water weekly (flower pots, buckets, tires).",
                "Install and repair window and door screens.",
                "Use insecticide-treated bed nets (ITNs) when sleeping in malaria-endemic zones."
            ],
            "content": "Aedes mosquitoes (which transmit Dengue) bite primarily during daytime hours, especially morning and late afternoon. Anopheles mosquitoes (which transmit Malaria) bite primarily from dusk to dawn."
        },
        {
            "id": "prev_food_water_safety",
            "title": "Food Safety & Clean Drinking Water Standards",
            "category": "prevention",
            "source": "WHO Five Keys to Safer Food / CDC",
            "url": "https://www.who.int/activities/promoting-safe-food-handling",
            "summary": "Essential sanitary protocols to prevent foodborne pathogens (Salmonella, E. coli, Campylobacter, Typhoid).",
            "key_steps": [
                "Keep clean: wash hands before handling food and disinfect kitchen cutting boards and surfaces.",
                "Separate raw meat, poultry, and seafood from ready-to-eat foods to prevent cross-contamination.",
                "Cook thoroughly: cook poultry and minced meats to safe internal temperatures (>= 165°F/74°C).",
                "Keep food at safe temperatures: refrigerate perishable food promptly below 40°F (4°C); do not leave cooked food at room temperature for > 2 hours.",
                "Use safe water and raw materials: boil or filter drinking water from unverified sources."
            ],
            "content": "Foodborne illnesses affect an estimated 600 million people annually. Strict adherence to temperature control and personal hygiene breaks the cycle of enteric transmission."
        }
    ]

    for doc in guides:
        path = KB_DIR / "prevention" / f"{doc['id']}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)


if __name__ == "__main__":
    ensure_dirs()
    create_expanded_diseases()
    create_expanded_symptoms()
    create_prevention_guides()
    print("Expanded medical knowledge base generated successfully.")
