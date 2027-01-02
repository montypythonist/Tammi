# TAMMI: True Adaptive Modeling Multiemotional Intelligence
## (Prototype glasses version)
True Adaptive Modeling Multiemotional Intelligence, or "TAMMI" for short, is an EI, emotional intelligence, that helps users correctly identify the emotions of others and interpret social cues more accurately. This project is targeted towards those who are neurodivergent, have some form of alexithymia, are hard of hearing/often need captions, or general difficulty towards perceiving social/emotional cues, however it is not restricted only to people with those conditions.

Prototype glasses version: the prototype code AND the PCB with basic components

Dataset models used are at the bottom :)


## Changelog + Announcements:

### Dec 27, 2026:
- got basic components planned out (like very vaguely and will be updated in a bit)
- changed code slightly

### Dec 24, 2026:
- added basic captions feature! (very laggy and chopped, will be refined in prototype)
- consolidated emotion detection category
    - specifically i removed audio emotion detection for now (captions will still be added tho)
    - all the models are planned to be updated anyways, i may bring back audio but we'll see
- clarified in `tammiDependencies.py` exact names of packages for pip purposes
- got rid of `tammiJSON.py` file and consolidated in `tammi.py`
- looking for more accurate models to use
- soon i will be beginning work for pcb prototype (meaning this branch will be finalized soon as it is purely the code prototype)

### Nov 16, 2025:
- JSON feature selection for easier customization of features and reduce lag of processes that the user does not want to run
- adjusted emotion bias/weights for better detection

### Sep 8, 2025:
- initial commit of doom (the pre-alpha version of TAMMI)


## Citations/Dataset Models:
### BEiT-Large fine-tuned on AffectNet for Emotion Detection
- Author: Tanneru (2025)
- Evaluated Accuracy: ~76.2%
- Source: https://huggingface.co/Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large