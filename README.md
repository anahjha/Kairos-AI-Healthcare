# Kairos – AI-Powered Rural Healthcare Assistance

**An AI-driven healthcare assistance system designed to support ASHA workers and improve access to preliminary healthcare support in underserved communities.**

---

## Overview

Kairos is a HealthTech project developed to explore the application of Artificial Intelligence in addressing healthcare accessibility challenges in rural and underserved communities.

The system focuses on supporting ASHA (Accredited Social Health Activist) workers through AI-assisted healthcare information processing and preliminary triage workflows, helping facilitate appropriate escalation to qualified healthcare professionals.

The project incorporates Large Language Models and biomedical language processing technologies to explore how AI can support community-level healthcare workflows.

## Problem Statement

Rural healthcare systems often face challenges involving limited medical infrastructure, shortages of healthcare professionals, and barriers to timely access to preliminary healthcare assistance.

ASHA workers play a critical role in connecting underserved communities with healthcare services. However, access to structured medical information and preliminary decision-support resources can remain limited.

Kairos explores the use of AI-driven technologies to support these workers through accessible and structured healthcare assistance.

## Objectives

- Explore the application of LLMs in healthcare assistance.
- Develop an AI-powered backend for preliminary healthcare information processing.
- Integrate specialised language models for healthcare-oriented NLP.
- Support structured preliminary assessment and appropriate escalation workflows.
- Prioritise human oversight, transparency, and responsible AI practices.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend development and AI pipeline |
| MedGemma 4B IT | Healthcare-oriented language model |
| LM Studio | Local model inference |
| Hugging Face Transformers | Language model integration |
| PubMedBERT | Biomedical NLP experimentation |
| ClinicalBERT | Clinical language model experimentation |

## AI Architecture & Implementation

The core engineering component of Kairos is its AI backend, built around the integration of healthcare-oriented language models.

### 1. MedGemma Integration

- Integrated Google's MedGemma 4B IT model.
- Used LM Studio as the local inference environment.
- Developed the application-side integration for healthcare-oriented language processing.

### 2. Biomedical Language Model Exploration

Explored specialised biomedical NLP models to investigate their potential applications in healthcare information processing.

- **PubMedBERT:** Experimentation with biomedical language representations.
- **ClinicalBERT:** Exploration of clinical text processing and healthcare-specific language understanding.

These models were explored as part of the development and evaluation process and should not be interpreted as independently deployed components of the final system.

### 3. AI Pipeline Development

Developed the central AI application logic responsible for bringing the individual components together.

Key areas of work included:

- Model integration and orchestration.
- Backend application logic.
- Communication between AI components.
- Integration testing and benchmarking.
- Development of a unified AI-assisted healthcare workflow.

## Project Status

The project reached completion with a functioning backend and AI pipeline.

The frontend/web interface remained incomplete due to the absence of a dedicated frontend development resource within the team. Consequently, the completed backend functionality and the proposed user-facing interface represent different stages of project completion.

## My Contribution

**AI/ML Pipeline Development & Architecture**

- Designed and developed the end-to-end AI pipeline.
- Implemented MedGemma 4B IT integration through LM Studio.
- Explored and experimented with PubMedBERT and ClinicalBERT.
- Developed the PubMed-related component and worked on its integration before removing the external PubMed API from the final implementation.
- Built the main application logic connecting the AI components.
- Worked on backend integration, model experimentation, benchmarking, and testing.

## Team

Developed collaboratively by a six-member team as a HealthTech initiative at KIIT University.

**Recognition:** Selected among the Top 100 teams at KIIT for the Smart India Hackathon (SIH) HealthTech initiative.

## Future Scope

- Development of a complete user-facing web interface.
- Further evaluation of healthcare-oriented language models.
- Enhanced voice-assisted interaction.
- Improved workflow visualisation and auditability.
- Further validation of AI-generated outputs and escalation mechanisms.

## Responsible AI & Disclaimer

Kairos is an experimental academic project and is not a clinically validated diagnostic system.

It is intended to explore AI-assisted healthcare support and does not replace qualified healthcare professionals, medical diagnosis, or treatment.

Human oversight remains essential in healthcare-related decision-making.
