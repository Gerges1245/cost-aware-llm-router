"""One-click AWS Academy Sandbox deployment script for Live Demo.

Usage:
    python -m aws.launch_demo

Paste the 3 lines from AWS Academy Sandbox -> Details -> AWS CLI -> Show
(aws_access_key_id, aws_secret_access_key, aws_session_token), and this script
will create the S3 bucket, upload data/code, launch a t3.medium EC2 instance,
run train_and_eval, and start the FastAPI Live Demo on port 8000.
"""

import argparse
import os
import zipfile
from pathlib import Path
import boto3

BUCKET_NAME = os.getenv("S3_BUCKET", "cs489-llm-router")
REGION = os.getenv("AWS_REGION", "us-east-1")
ROOT_DIR = Path(__file__).resolve().parent.parent


def read_credentials_from_input():
    if os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY"):
        return
    print("Paste the 3 AWS CLI lines from Sandbox -> Details -> Show (press Enter on an empty line when done):")
    lines = []
    while True:
        try:
            line = input().strip()
        except EOFError:
            break
        if not line:
            if lines:
                break
            continue
        lines.append(line)
    for line in lines:
        if "=" in line:
            k, v = line.split("=", 1)
            k = k.strip().lower()
            v = v.strip()
            if k == "aws_access_key_id":
                os.environ["AWS_ACCESS_KEY_ID"] = v
            elif k == "aws_secret_access_key":
                os.environ["AWS_SECRET_ACCESS_KEY"] = v
            elif k == "aws_session_token":
                os.environ["AWS_SESSION_TOKEN"] = v
    os.environ["AWS_DEFAULT_REGION"] = REGION


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-upload", action="store_true", help="Skip S3 upload if already uploaded.")
    args = parser.parse_args()

    read_credentials_from_input()

    s3 = boto3.client("s3", region_name=REGION)
    ec2 = boto3.client("ec2", region_name=REGION)
    ssm = boto3.client("ssm", region_name=REGION)

    # 1. Create S3 bucket
    existing = [b["Name"] for b in s3.list_buckets()["Buckets"]]
    if BUCKET_NAME not in existing:
        s3.create_bucket(Bucket=BUCKET_NAME)
        print(f"[1/4] Created S3 bucket: s3://{BUCKET_NAME}")
    else:
        print(f"[1/4] Using existing S3 bucket: s3://{BUCKET_NAME}")

    # 2. Zip & upload code + processed data
    if not args.skip_upload:
        zip_path = ROOT_DIR / "code_bundle.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for fname in ["requirements.txt", "Dockerfile", "README.md"]:
                z.write(ROOT_DIR / fname, arcname=fname)
            for folder in ["src", "aws"]:
                for ext in ("*.py", "*.sh"):
                    for f in (ROOT_DIR / folder).rglob(ext):
                        z.write(f, arcname=f.relative_to(ROOT_DIR).as_posix())
        s3.upload_file(str(zip_path), BUCKET_NAME, "code/cloud-llm-router.zip")
        zip_path.unlink()

        proc_dir = ROOT_DIR / "data" / "processed"
        for f in proc_dir.iterdir():
            if f.is_file():
                print(f"  Uploading {f.name} -> s3://{BUCKET_NAME}/data/processed/{f.name}")
                s3.upload_file(str(f), BUCKET_NAME, f"data/processed/{f.name}")
        print("[2/4] Uploaded code and processed data to S3.")
    else:
        print("[2/4] Skipped S3 upload (--skip-upload).")

    # 3. Security group & key pair
    vpcs = ec2.describe_vpcs()["Vpcs"]
    vpc_id = next((v["VpcId"] for v in vpcs if v.get("IsDefault")), vpcs[0]["VpcId"])
    subnets = ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": [vpc_id]}])["Subnets"]
    subnet_id = next((s["SubnetId"] for s in subnets if s.get("MapPublicIpOnLaunch")), subnets[0]["SubnetId"])

    sg_name = "cs489-llm-router-sg"
    sgs = ec2.describe_security_groups(
        Filters=[{"Name": "group-name", "Values": [sg_name]}, {"Name": "vpc-id", "Values": [vpc_id]}]
    )["SecurityGroups"]
    if sgs:
        sg_id = sgs[0]["GroupId"]
    else:
        sg_id = ec2.create_security_group(GroupName=sg_name, Description="CS489 LLM Router SG", VpcId=vpc_id)["GroupId"]
        ec2.authorize_security_group_ingress(
            GroupId=sg_id,
            IpPermissions=[
                {"IpProtocol": "tcp", "FromPort": 22, "ToPort": 22, "IpRanges": [{"CidrIp": "0.0.0.0/0"}]},
                {"IpProtocol": "tcp", "FromPort": 8000, "ToPort": 8000, "IpRanges": [{"CidrIp": "0.0.0.0/0"}]},
            ],
        )

    key_name = "cs489-router-key"
    pem_path = ROOT_DIR / f"{key_name}.pem"
    if key_name not in [k["KeyName"] for k in ec2.describe_key_pairs()["KeyPairs"]]:
        kp = ec2.create_key_pair(KeyName=key_name)
        if pem_path.exists():
            os.chmod(pem_path, 0o600)
            pem_path.unlink()
        pem_path.write_text(kp["KeyMaterial"], encoding="utf-8")

    def build_user_data(include_env_creds: bool = False) -> str:
        creds_env = ""
        svc_creds = ""
        if include_env_creds:
            ak = os.getenv("AWS_ACCESS_KEY_ID", "")
            sk = os.getenv("AWS_SECRET_ACCESS_KEY", "")
            st = os.getenv("AWS_SESSION_TOKEN", "")
            creds_env = f"export AWS_ACCESS_KEY_ID={ak}\nexport AWS_SECRET_ACCESS_KEY={sk}\n"
            svc_creds = f'Environment="AWS_ACCESS_KEY_ID={ak}"\nEnvironment="AWS_SECRET_ACCESS_KEY={sk}"\n'
            if st:
                creds_env += f"export AWS_SESSION_TOKEN={st}\n"
                svc_creds += f'Environment="AWS_SESSION_TOKEN={st}"\n'

        return f"""#!/bin/bash
exec > /var/log/user-data.log 2>&1
set -euxo pipefail
apt-get update -y
apt-get install -y python3-pip python3-venv unzip awscli curl

{creds_env}export S3_BUCKET={BUCKET_NAME}
export AWS_REGION={REGION}

mkdir -p /opt/cloud-llm-router
cd /opt/cloud-llm-router
aws s3 cp s3://{BUCKET_NAME}/code/cloud-llm-router.zip .
unzip -o cloud-llm-router.zip
aws s3 sync s3://{BUCKET_NAME}/data/processed data/processed

python3 -m venv venv
source venv/bin/activate
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt

python -m src.train_and_eval --upload-s3 > /opt/cloud-llm-router/train_eval.log 2>&1

cat << 'EOF' > /etc/systemd/system/cloud-router.service
[Unit]
Description=Cost-Aware LLM Query Router FastAPI Service
After=network.target

[Service]
User=root
WorkingDirectory=/opt/cloud-llm-router
Environment="S3_BUCKET={BUCKET_NAME}"
Environment="AWS_REGION={REGION}"
{svc_creds}ExecStart=/opt/cloud-llm-router/venv/bin/uvicorn src.api:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable cloud-router
systemctl start cloud-router
"""


    # 4. Launch EC2 t3.medium with UserData (CPU PyTorch + systemd)
    ami_id = ssm.get_parameter(
        Name="/aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id"
    )["Parameter"]["Value"]

    print("[3/4] Launching EC2 t3.medium...")
    run_kwargs = dict(
        ImageId=ami_id,
        InstanceType="t3.medium",
        MinCount=1,
        MaxCount=1,
        KeyName=key_name,
        NetworkInterfaces=[{
            "SubnetId": subnet_id,
            "DeviceIndex": 0,
            "AssociatePublicIpAddress": True,
            "Groups": [sg_id],
        }],
        TagSpecifications=[{
            "ResourceType": "instance",
            "Tags": [{"Key": "Name", "Value": "CS489-LLM-Router-Server"}],
        }],
    )
    try:
        resp = ec2.run_instances(
            **run_kwargs,
            IamInstanceProfile={"Name": "LabInstanceProfile"},
            UserData=build_user_data(include_env_creds=False),
        )
    except Exception as exc:
        if "PassRole" not in str(exc) and "UnauthorizedOperation" not in str(exc):
            raise
        print("  iam:PassRole not permitted for this key; falling back to env credentials on EC2...")
        resp = ec2.run_instances(
            **run_kwargs,
            UserData=build_user_data(include_env_creds=True),
        )
    inst_id = resp["Instances"][0]["InstanceId"]
    ec2.get_waiter("instance_running").wait(InstanceIds=[inst_id])
    ip = ec2.describe_instances(InstanceIds=[inst_id])["Reservations"][0]["Instances"][0]["PublicIpAddress"]
    print(f"[4/4] EC2 Running! InstanceId={inst_id}")
    print(f"Wait ~3 minutes for setup, then open: http://{ip}:8000")


if __name__ == "__main__":
    main()
