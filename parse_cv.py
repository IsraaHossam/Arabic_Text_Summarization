import json
from docx import Document

def parse_cv(docx_path):
    doc = Document(docx_path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    cv_data = {
        "name": "",
        "title": "",
        "contact": "",
        "summary": "",
        "experience": [],
        "education": "",
        "skills": []
    }

    current_section = None
    experience_items = []
    skills_items = []

    for para in paragraphs:
        if para == "Israa Hossam Eldin":
            cv_data["name"] = para
        elif para == ".NET Backend Developer":
            cv_data["title"] = para
        elif "hisraa262@icloud.com" in para:
            cv_data["contact"] = para
        elif para == "SUMMARY":
            current_section = "summary"
        elif para == "EXPERIENCE":
            current_section = "experience"
        elif para == "EDUCATION":
            current_section = "education"
        elif para == "SKILLS":
            current_section = "skills"
        else:
            if current_section == "summary":
                cv_data["summary"] = para
            elif current_section == "experience":
                if para.startswith("•"):
                    experience_items.append(para[1:].strip())
                elif para and not para.startswith("•"):
                    if experience_items:
                        cv_data["experience"].append(" ".join(experience_items))
                        experience_items = []
                    experience_items.append(para)
            elif current_section == "education":
                cv_data["education"] = para
            elif current_section == "skills":
                if para.startswith("•"):
                    cv_data["skills"].append(para[1:].strip())

    # Handle last experience item
    if experience_items:
        cv_data["experience"].append(" ".join(experience_items))

    return cv_data

if __name__ == "__main__":
    cv_data = parse_cv("/vercel/sandbox/uploads/Israa_Hossam_CV.docx")
    with open("/vercel/sandbox/cv_data.json", "w") as f:
        json.dump(cv_data, f, indent=4)
    print("CV data parsed and saved to cv_data.json")