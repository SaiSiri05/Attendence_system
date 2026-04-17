import os
import shutil
import stat

print("🗑️ Delete Person Script Started")

name = input("👉 Enter EXACT name to delete: ")
person_path = os.path.join("dataset", name)

def force_delete(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception as e:
        print("Still failed:", e)

if os.path.exists(person_path):
    try:
        # 🔥 REMOVE ALL FILE LOCK ISSUES
        for root, dirs, files in os.walk(person_path):
            for file in files:
                file_path = os.path.join(root, file)
                os.chmod(file_path, stat.S_IWRITE)

        shutil.rmtree(person_path, onerror=force_delete)

        print(f"✅ {name} deleted successfully")

    except Exception as e:
        print("❌ Error:", e)
else:
    print("❌ Person not found")