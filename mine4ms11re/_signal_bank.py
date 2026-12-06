"""Age-Friendly 4Ms 34-signal phenotype bank (carried over unchanged from v6)."""
from typing import Any, Dict, List

SIGNAL_BANK: Dict[str, List[Dict[str, Any]]] = {
    "what_matters": [
        {
            "signal_id": "wm_goals_of_care",
            "name": "Goals of care documented or clarified",
            "direction": "protective",
            "category": "What Matters",
            "description": "Resident or surrogate goals of care discussed, documented, or reviewed.",
            "prototypes": ["goals of care discussed", "goals of care documented", "family wants comfort focus", "discussed resident wishes"],
            "exclusions": ["no goals of care discussed", "goals unclear", "conflict over goals"]
        },
        {
            "signal_id": "wm_advance_directive_dnr",
            "name": "Advance care planning or DNR active",
            "direction": "protective",
            "category": "What Matters",
            "description": "DNR, DNI, POLST, or advance directive active, confirmed, or reviewed.",
            "prototypes": ["DNR order confirmed", "DNR in chart", "POLST indicates do not resuscitate", "advance directive reviewed"],
            "exclusions": ["full code requested", "rescinded DNR"]
        },
        {
            "signal_id": "wm_treat_in_place_pref",
            "name": "Preference to treat in place",
            "direction": "protective",
            "category": "What Matters",
            "description": "Resident or family expressed explicit desire to manage condition at the facility without transfer.",
            "prototypes": ["family prefers to treat here", "resident wants to stay at facility", "wants to avoid hospital if possible", "prefer treat in place"],
            "exclusions": ["family demands transfer", "resident insists on ER"]
        },
        {
            "signal_id": "wm_avoid_hospital_transfer",
            "name": "Explicit transfer avoidance requested",
            "direction": "protective",
            "category": "What Matters",
            "description": "Explicit request by resident, proxy, or provider to avoid ED transfer.",
            "prototypes": ["do not send to ER", "avoid emergency room", "keep resident here", "transfer not wanted"],
            "exclusions": ["send to ER immediately", "needs emergency evaluation"]
        },
        {
            "signal_id": "wm_palliative_comfort_focus",
            "name": "Palliative or comfort care focus",
            "direction": "protective",
            "category": "What Matters",
            "description": "Palliative approach, comfort measures only, or hospice enrollment discussed.",
            "prototypes": ["comfort care only", "palliative approach", "focus on comfort", "hospice consult requested"],
            "exclusions": ["aggressive curative measures", "intubation wanted"]
        },
        {
            "signal_id": "wm_refusal_of_intervention",
            "name": "Refusal of specific aggressive interventions",
            "direction": "protective",
            "category": "What Matters",
            "description": "Resident or proxy refused specific interventions such as feeding tube, dialysis, or ICU care.",
            "prototypes": ["refused feeding tube", "declined ICU admission", "refused aggressive measures", "declined invasive testing"],
            "exclusions": ["consented to all interventions", "wants all measures"]
        },
        {
            "signal_id": "wm_family_surrogate_conflict",
            "name": "Surrogate or family conflict over care plan",
            "direction": "risk",
            "category": "What Matters",
            "description": "Disagreement among family members, POA disputes, or conflict with clinical team regarding transfer.",
            "prototypes": ["family disagree on care plan", "POA demanding transfer against orders", "family conflict over hospitalization", "dispute between surrogates"],
            "exclusions": ["family in agreement", "surrogate agrees with plan"]
        },
        {
            "signal_id": "wm_unclear_care_wishes",
            "name": "Unclear or missing resident care preferences",
            "direction": "risk",
            "category": "What Matters",
            "description": "Unable to determine resident wishes, proxy unavailable, or advance directive missing from record.",
            "prototypes": ["care preferences unknown", "advance directive missing from chart", "proxy unavailable to confirm wishes", "cannot verify code status"],
            "exclusions": ["wishes clearly documented", "POA confirmed wishes"]
        }
    ],
    "medication": [
        {
            "signal_id": "med_polypharmacy_review",
            "name": "Acute polypharmacy or medication reconciliation trigger",
            "direction": "risk",
            "category": "Medication",
            "description": "Discussion of high medication burden, reconciliation needed, or potential drug interaction.",
            "prototypes": ["polypharmacy concern", "on more than 10 medications", "med reconciliation needed", "drug interaction suspected"],
            "exclusions": ["medication list reconciled", "tolerating medications well"]
        },
        {
            "signal_id": "med_high_risk_med_change",
            "name": "Recent high-risk medication change",
            "direction": "risk",
            "category": "Medication",
            "description": "Recent start, stop, or dose change of anticoagulant, insulin, opioid, or psychotropic agent.",
            "prototypes": ["started new blood thinner", "increased insulin dose", "recent opioid titration", "started psychotropic med"],
            "exclusions": ["medications unchanged", "long-standing stable dose"]
        },
        {
            "signal_id": "med_adverse_drug_effect",
            "name": "Suspected adverse drug reaction or toxicity",
            "direction": "risk",
            "category": "Medication",
            "description": "Adverse drug event suspected, including hypoglycemia from insulin, bleeding from anticoagulant, or sedating effect.",
            "prototypes": ["possible drug toxicity", "hypoglycemia from glipizide", "bleeding likely from Eliquis", "over-sedated from medication"],
            "exclusions": ["no drug side effects noted", "adverse reaction ruled out"]
        },
        {
            "signal_id": "med_deprescribing_order",
            "name": "Deprescribing or dose reduction initiated on-site",
            "direction": "protective",
            "category": "Medication",
            "description": "Provider reduced or discontinued unnecessary or risky medication at facility.",
            "prototypes": ["deprescribed sedating medication", "reduced diuretic dose", "discontinued unnecessary med", "tapered off opioid"],
            "exclusions": ["increased med dose", "added new medications"]
        },
        {
            "signal_id": "med_oral_route_failure",
            "name": "Unable to tolerate oral medications",
            "direction": "risk",
            "category": "Medication",
            "description": "Resident unable to swallow, vomiting medications, or refusing oral intake.",
            "prototypes": ["cannot swallow pills", "vomiting oral medications", "refusing oral meds", "dysphagia preventing med intake"],
            "exclusions": ["taking pills easily", "tolerating oral medications"]
        },
        {
            "signal_id": "med_iv_sq_therapy_avail",
            "name": "On-site parenteral (IV/SQ) therapy administered",
            "direction": "protective",
            "category": "Medication",
            "description": "IV or subcutaneous fluids, antibiotics, or medications initiated at the nursing facility.",
            "prototypes": ["started IV fluids on-site", "giving SQ hydration", "initiated IV antibiotics at facility", "access established for on-site therapy"],
            "exclusions": ["cannot do IV here", "unable to obtain IV access", "no IV capability"]
        },
        {
            "signal_id": "med_anticoagulation_bleeding_risk",
            "name": "Anticoagulation management concern or minor bleed",
            "direction": "risk",
            "category": "Medication",
            "description": "Supratherapeutic INR, hematuria, epistaxis, or bruising on anticoagulant therapy.",
            "prototypes": ["INR elevated supratherapeutic", "hematuria on warfarin", "epistaxis on Eliquis", "bruising on blood thinner"],
            "exclusions": ["therapeutic INR", "no signs of bleeding"]
        },
        {
            "signal_id": "med_pharmacy_consult_completed",
            "name": "Pharmacy or provider medication review completed on-site",
            "direction": "protective",
            "category": "Medication",
            "description": "Consultant pharmacist or provider reviewed regimen and optimized therapy at the facility.",
            "prototypes": ["pharmacist reviewed med regimen", "provider adjusted medications on-site", "pharmacy consult completed", "orders clarified with provider"],
            "exclusions": ["pharmacy unavailable", "provider med review pending"]
        }
    ],
    "mentation": [
        {
            "signal_id": "men_acute_confusion_delirium",
            "name": "Acute altered mental status or delirium screening trigger",
            "direction": "risk",
            "category": "Mentation",
            "description": "Sudden onset confusion, fluctuation in attention, acute lethargy, or positive delirium screen.",
            "prototypes": ["acute confusion today", "delirium screen positive", "sudden change in mental status", "fluctuating alertness today"],
            "exclusions": ["baseline chronic dementia", "alert and oriented at baseline", "no acute change in cognition"]
        },
        {
            "signal_id": "men_lethargy_somnolence",
            "name": "Acute lethargy, stupor, or difficult to arouse",
            "direction": "risk",
            "category": "Mentation",
            "description": "Marked decrease in responsiveness, difficult to wake, somnolence beyond baseline.",
            "prototypes": ["difficult to arouse today", "lethargic not waking for meals", "somnolent and poorly responsive", "obtunded compared to baseline"],
            "exclusions": ["awake and responsive", "sleepy at normal bedtime only"]
        },
        {
            "signal_id": "men_agitation_bpsd_episode",
            "name": "Severe acute agitation, combativeness, or BPSD crisis",
            "direction": "risk",
            "category": "Mentation",
            "description": "Acute behavioral escalation, combative behavior, severe restlessness or agitation risking safety.",
            "prototypes": ["combative with nursing staff", "severe behavioral escalation", "agitated and striking out", "screaming and restless"],
            "exclusions": ["calm and cooperative", "behavior redirected easily"]
        },
        {
            "signal_id": "men_reversible_delirium_cause_found",
            "name": "Reversible trigger for delirium identified and treated on-site",
            "direction": "protective",
            "category": "Mentation",
            "description": "UTI, constipation, dehydration, pain, or med side effect identified as cause and treated in-facility.",
            "prototypes": ["delirium due to fecal impaction treated", "confusion resolved after pain managed", "UTI identified causing delirium treating on-site", "dehydration treated with improvement in alertness"],
            "exclusions": ["cause of delirium unknown", "delirium worsening despite treatment"]
        },
        {
            "signal_id": "men_hallucinations_psychosis",
            "name": "Acute hallucinations, delusions, or perceptual disturbances",
            "direction": "risk",
            "category": "Mentation",
            "description": "New or acute worsening of visual or auditory hallucinations, paranoid delusions, or severe distress.",
            "prototypes": ["new visual hallucinations", "paranoid delusions frightening resident", "seeing people in room not there", "acute psychotic symptoms"],
            "exclusions": ["chronic stable hallucinations not distressing", "no hallucinations reported"]
        },
        {
            "signal_id": "men_non_pharm_deescalation_success",
            "name": "Successful non-pharmacological behavioral de-escalation",
            "direction": "protective",
            "category": "Mentation",
            "description": "Staff successfully used distraction, quiet environment, reorientation, or family presence to calm resident.",
            "prototypes": ["redirected with music and snacks", "calmed after family arrived", "reorientation successful", "non-pharm de-escalation effective"],
            "exclusions": ["redirection failed", "unable to de-escalate"]
        },
        {
            "signal_id": "men_baseline_dementia_stable",
            "name": "Chronic baseline dementia without acute change verified",
            "direction": "protective",
            "category": "Mentation",
            "description": "Provider or nurse confirms cognition is at resident's baseline without acute super-imposed change.",
            "prototypes": ["cognition is baseline for resident", "chronic dementia stable", "not an acute change in mental status", "at usual cognitive baseline"],
            "exclusions": ["acute mental status change", "not at baseline"]
        },
        {
            "signal_id": "men_substance_withdrawal_sedation",
            "name": "Suspected sedative toxicity or substance-related change",
            "direction": "risk",
            "category": "Mentation",
            "description": "Mental status change suspected to be from over-sedation, benzodiazepine, opioid, or withdrawal.",
            "prototypes": ["over-sedated from lorazepam", "possible opioid induced sedation", "alcohol withdrawal suspected", "sedative side effect"],
            "exclusions": ["no sedating medications given", "no withdrawal signs"]
        },
        {
            "signal_id": "men_psychiatric_consult_available",
            "name": "Psychiatric or behavioral health consult on-site",
            "direction": "protective",
            "category": "Mentation",
            "description": "Psychiatric nurse, provider, or social work evaluated resident at the facility.",
            "prototypes": ["psych consult evaluated resident", "behavioral health plan updated", "psychiatrist reviewed orders on-site", "social work de-escalation plan in place"],
            "exclusions": ["no psychiatric support available", "psych consult unavailable"]
        }
    ],
    "mobility": [
        {
            "signal_id": "mob_acute_fall_with_injury",
            "name": "Acute fall incident with suspected physical trauma or fracture",
            "direction": "risk",
            "category": "Mobility",
            "description": "Fall with head strike, laceration, limb deformity, severe pain, or inability to bear weight.",
            "prototypes": ["fall with head strike", "unable to bear weight after fall", "limb deformity noted post fall", "fall with severe hip pain"],
            "exclusions": ["fall without injury", "ambulating normally after fall", "no pain or trauma after fall"]
        },
        {
            "signal_id": "mob_fall_without_injury",
            "name": "Fall event without injury, vital signs stable",
            "direction": "protective",
            "category": "Mobility",
            "description": "Fall occurred, neurological checks negative, no head strike, full range of motion, ambulating at baseline.",
            "prototypes": ["fall with zero injury noted", "neuro checks normal post fall", "full ROM and no pain after fall", "unwitnessed fall no injury found"],
            "exclusions": ["head strike noted", "unable to bear weight", "fracture suspected"]
        },
        {
            "signal_id": "mob_bedside_xray_fracture_ruleout",
            "name": "Bedside mobile radiography ordered to rule out fracture",
            "direction": "protective",
            "category": "Mobility",
            "description": "Mobile on-site X-ray ordered for hip, shoulder, or extremity to assess treat-in-place safety.",
            "prototypes": ["ordered portable X-ray of hip", "mobile X-ray coming to rule out fracture", "bedside radiography ordered for leg", "X-ray negative for acute fracture on-site"],
            "exclusions": ["no X-ray available", "must go to ER for X-ray"]
        },
        {
            "signal_id": "mob_acute_loss_of_ambulation",
            "name": "Acute sudden decline in transfer or ambulation ability",
            "direction": "risk",
            "category": "Mobility",
            "description": "Resident suddenly unable to stand, transfer, or walk compared to baseline functional level.",
            "prototypes": ["sudden inability to bear weight", "acute loss of transfer ability", "unable to walk today baseline independent", "acute weakness preventing transfers"],
            "exclusions": ["mobility at baseline", "transferring with usual assist"]
        },
        {
            "signal_id": "mob_pt_ot_mobility_eval",
            "name": "Physical or occupational therapy evaluation on-site",
            "direction": "protective",
            "category": "Mobility",
            "description": "PT or OT evaluated resident mobility, transfer safety, or provided assistive device on-site.",
            "prototypes": ["PT evaluated transfer safety", "OT assessed resident mobility", "therapist recommended wheelchair modification", "restorative nursing plan in place"],
            "exclusions": ["therapy discontinued", "no therapy available"]
        },
        {
            "signal_id": "mob_new_pressure_injury",
            "name": "New or deteriorating stage 3/4 pressure ulcer",
            "direction": "risk",
            "category": "Mobility",
            "description": "Deep tissue injury, stage 3 or 4 decubitus ulcer, wound breakdown, or infection concern.",
            "prototypes": ["new stage 3 pressure ulcer", "sacral wound deteriorating with foul odor", "deep tissue injury expanding", "infected pressure ulcer noted"],
            "exclusions": ["stage 1 redness resolving", "wound healing well"]
        },
        {
            "signal_id": "mob_wound_care_treatment_onsite",
            "name": "Specialized wound care or nursing treatment administered on-site",
            "direction": "protective",
            "category": "Mobility",
            "description": "Wound nurse or APRN dressed, debrided, or treated ulcer with negative pressure or specialized dressing.",
            "prototypes": ["wound care nurse dressed ulcer", "applied specialized wound dressing on-site", "wound treatment protocol initiated at facility", "wound debridement completed on-site"],
            "exclusions": ["wound care unavailable", "requires surgical debridement at hospital"]
        },
        {
            "signal_id": "mob_acute_joint_swelling_gout",
            "name": "Acute localized joint swelling or arthritis flare",
            "direction": "protective",
            "category": "Mobility",
            "description": "Suspected gout, pseudogout, or chronic joint flare managed on-site with analgesics or colchicine.",
            "prototypes": ["acute gout flare in toe", "joint swelling managed on-site", "colchicine started for gout", "knee effusion managed at facility"],
            "exclusions": ["septic arthritis suspected", "joint requiring surgical washout"]
        },
        {
            "signal_id": "mob_restorative_nursing_assist",
            "name": "Restorative nursing or two-person assist mobilized",
            "direction": "protective",
            "category": "Mobility",
            "description": "Additional staffing or restorative nursing assigned to maintain safe mobility without transfer.",
            "prototypes": ["placed on two person assist for safety", "restorative nursing assigned for ambulation", "fall precautions and low bed implemented", "assistive device provided at bedside"],
            "exclusions": ["staffing unable to manage assist", "resident unsafe without transfer"]
        }
    ]
}

