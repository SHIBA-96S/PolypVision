import os
import requests

BASE_URL = "http://127.0.0.1:8000"

def test_endpoints():
    print("Testing GET / ...")
    r = requests.get(f"{BASE_URL}/")
    assert r.status_code == 200, f"Root failed: {r.text}"
    print("  -> OK:", r.json()["project"])

    print("Testing GET /health ...")
    r = requests.get(f"{BASE_URL}/health")
    assert r.status_code == 200, f"Health failed: {r.text}"
    health_data = r.json()
    print("  -> OK, status:", health_data["status"], "| Available models:", health_data["available_models"])

    print("Testing GET /about ...")
    r = requests.get(f"{BASE_URL}/about")
    assert r.status_code == 200, f"About failed: {r.text}"
    print("  -> OK, Title:", r.json()["title"][:40], "...")

    sample_path = "backend/samples/test_sample_1.jpg"
    if not os.path.exists(sample_path):
        sample_path = "samples/test_sample_1.jpg"

    if os.path.exists(sample_path):
        print(f"Testing POST /predict with Attention U-Net using {sample_path} ...")
        with open(sample_path, "rb") as f:
            files = {"file": ("test.jpg", f, "image/jpeg")}
            data = {"model_type": "attention_unet"}
            r = requests.post(f"{BASE_URL}/predict", files=files, data=data)
            assert r.status_code == 200, f"Predict failed: {r.text}"
            res = r.json()
            print("  -> OK, Model:", res["model_name"])
            print(f"  -> Inference Time: {res['inference_time_ms']} ms")
            print(f"  -> Polyp Detected: {res['polyp_detected']}, Area: {res['polyp_area_percentage']}%")
            assert "mask_base64" in res and res["mask_base64"].startswith("data:image/png;base64,")
            assert "overlay_base64" in res and res["overlay_base64"].startswith("data:image/png;base64,")

        print(f"Testing POST /predict with Standard U-Net using {sample_path} ...")
        with open(sample_path, "rb") as f:
            files = {"file": ("test.jpg", f, "image/jpeg")}
            data = {"model_type": "unet"}
            r = requests.post(f"{BASE_URL}/predict", files=files, data=data)
            assert r.status_code == 200, f"Predict unet failed: {r.text}"
            res = r.json()
            print("  -> OK, Model:", res["model_name"])
            print(f"  -> Inference Time: {res['inference_time_ms']} ms")
    else:
        print("Sample test image not found to test /predict.")

    print("\nAll API tests completed successfully!")

if __name__ == "__main__":
    test_endpoints()
