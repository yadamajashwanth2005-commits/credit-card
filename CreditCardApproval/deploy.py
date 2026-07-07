import os
from ibm_watson_machine_learning import APIClient

# IBM Cloud API Key and ML Instance Location
# Replace these with your actual credentials or set them as environment variables
API_KEY = os.environ.get("IBM_CLOUD_API_KEY", "YOUR_API_KEY_HERE")
LOCATION = os.environ.get("IBM_CLOUD_LOCATION", "us-south") # e.g., us-south, eu-gb

# WML Credentials
wml_credentials = {
    "apikey": API_KEY,
    "url": f"https://{LOCATION}.ml.cloud.ibm.com"
}

def deploy_model():
    print("Connecting to IBM Watson Machine Learning...")
    try:
        client = APIClient(wml_credentials)
        print("Connected successfully.")
    except Exception as e:
        print(f"Failed to connect: {e}")
        return
        
    # Space ID - create a deployment space in IBM Cloud and provide the ID
    SPACE_ID = os.environ.get("IBM_SPACE_ID", "YOUR_SPACE_ID_HERE")
    try:
        client.set.default_space(SPACE_ID)
    except Exception as e:
        print(f"Failed to set space ID. Ensure SPACE_ID is correct. Error: {e}")
        return

    # 1. Store the model in WML
    sofware_spec_uid = client.software_specifications.get_id_by_name("runtime-22.2-py3.10")
    
    metadata = {
        client.repository.ModelMetaNames.NAME: 'Credit Card Approval Model',
        client.repository.ModelMetaNames.TYPE: 'scikit-learn_1.1',
        client.repository.ModelMetaNames.SOFTWARE_SPEC_UID: sofware_spec_uid
    }
    
    print("Uploading model to IBM Cloud...")
    try:
        published_model = client.repository.store_model(
            model='model.pkl',
            meta_props=metadata
        )
        model_uid = client.repository.get_model_id(published_model)
        print(f"Model successfully published with UID: {model_uid}")
    except Exception as e:
        print(f"Failed to upload model: {e}")
        return
        
    # 2. Deploy the model
    print("Deploying model as an online service...")
    deploy_meta = {
        client.deployments.ConfigurationMetaNames.NAME: "Credit Card Approval Prediction Deployment",
        client.deployments.ConfigurationMetaNames.ONLINE: {}
    }
    
    try:
        created_deployment = client.deployments.create(model_uid, meta_props=deploy_meta)
        deployment_uid = client.deployments.get_uid(created_deployment)
        print(f"Model successfully deployed! Deployment UID: {deployment_uid}")
        
        scoring_url = client.deployments.get_scoring_href(created_deployment)
        print(f"Scoring Endpoint URL: {scoring_url}")
        print("\nUse this endpoint URL in your application with your IAM token for real-time predictions.")
        
    except Exception as e:
        print(f"Deployment failed: {e}")

if __name__ == '__main__':
    if API_KEY == "YOUR_API_KEY_HERE":
        print("Please configure your IBM Cloud credentials in deploy.py before running.")
    else:
        deploy_model()
