# Phase 3: AWS EC2 Provisioning Runbook

Follow these exact AWS CLI commands (or equivalent AWS Console steps) to provision a least-privilege `t3.small` Ubuntu 22.04 instance with an Elastic IP and a CloudWatch billing alarm.

> **Prerequisite:** Configure AWS CLI (`aws configure`) with your IAM user/profile and choose your target region (examples below use `us-east-1`).

---

## 1. Create the EC2 Key Pair

Creates an RSA SSH key pair and restricts local permissions so SSH accepts it.

```bash
aws ec2 create-key-pair \
  --region us-east-1 \
  --key-name predictify-key \
  --query 'KeyMaterial' \
  --output text > predictify-key.pem

chmod 400 predictify-key.pem
```

- **Console equivalent:** EC2 -> Key Pairs -> Create key pair -> Name: `predictify-key`, Type: RSA, Format: `.pem`.

---

## 2. Create a Least-Privilege Security Group

Allows SSH (`22`) **only from your current public IP**, and HTTP/HTTPS (`80`, `443`) publicly.

```bash
# Find your current public IPv4 address
MY_IP=$(curl -s https://checkip.amazonaws.com)
echo "Restricting SSH to: ${MY_IP}/32"

# Get your default VPC ID
VPC_ID=$(aws ec2 describe-vpcs \
  --region us-east-1 \
  --filters "Name=isDefault,Values=true" \
  --query "Vpcs[0].VpcId" \
  --output text)

# Create Security Group
SG_ID=$(aws ec2 create-security-group \
  --region us-east-1 \
  --group-name predictify-sg \
  --description "Predictify ML API: SSH from owner IP, HTTP/HTTPS public" \
  --vpc-id "$VPC_ID" \
  --query "GroupId" \
  --output text)

# Inbound rules
aws ec2 authorize-security-group-ingress --region us-east-1 --group-id "$SG_ID" \
  --protocol tcp --port 22 --cidr "${MY_IP}/32"

aws ec2 authorize-security-group-ingress --region us-east-1 --group-id "$SG_ID" \
  --protocol tcp --port 80 --cidr 0.0.0.0/0

aws ec2 authorize-security-group-ingress --region us-east-1 --group-id "$SG_ID" \
  --protocol tcp --port 443 --cidr 0.0.0.0/0
```

- **Console equivalent:** EC2 -> Security Groups -> Create security group -> add Inbound rules: `SSH (22)` Source `My IP`, `HTTP (80)` `0.0.0.0/0`, `HTTPS (443)` `0.0.0.0/0`.

---

## 3. Launch the `t3.small` Ubuntu 22.04 EC2 Instance

Looks up the official Canonical Ubuntu 22.04 LTS AMI ID via SSM Parameter Store and launches a `t3.small` instance (2 vCPU, 2 GiB RAM, 20 GiB gp3 root volume).

```bash
AMI_ID=$(aws ssm get-parameters \
  --region us-east-1 \
  --names /aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id \
  --query "Parameters[0].Value" \
  --output text)

INSTANCE_ID=$(aws ec2 run-instances \
  --region us-east-1 \
  --image-id "$AMI_ID" \
  --instance-type t3.small \
  --key-name predictify-key \
  --security-group-ids "$SG_ID" \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":20,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=predictify-api}]' \
  --query "Instances[0].InstanceId" \
  --output text)

echo "Launched instance: $INSTANCE_ID"
aws ec2 wait instance-running --region us-east-1 --instance-ids "$INSTANCE_ID"
```

> **IAM Role note (per `architecture.md`):** Attach no IAM role unless enabling the CloudWatch agent (if used, attach `CloudWatchAgentServerPolicy` only).

---

## 4. Allocate and Associate an Elastic IP

Gives the instance a stable public IPv4 address across stops/restarts.

```bash
ALLOC_ID=$(aws ec2 allocate-address \
  --region us-east-1 \
  --domain vpc \
  --query "AllocationId" \
  --output text)

aws ec2 associate-address \
  --region us-east-1 \
  --instance-id "$INSTANCE_ID" \
  --allocation-id "$ALLOC_ID"

ELASTIC_IP=$(aws ec2 describe-addresses \
  --region us-east-1 \
  --allocation-ids "$ALLOC_ID" \
  --query "Addresses[0].PublicIp" \
  --output text)

echo "Elastic IP: $ELASTIC_IP"
```

- **Optional DNS:** In Route 53 (or your DNS provider), create an `A` record pointing `api.yourdomain.com` -> `$ELASTIC_IP`.
- **Verify SSH:** `ssh -i predictify-key.pem ubuntu@$ELASTIC_IP`

---

## 5. Set Up Billing & Instance Health Alarms (CloudWatch)

> **Billing alerts prerequisite:** In the AWS Console, go to **Billing and Cost Management -> Billing Preferences** and enable **Receive CloudWatch Billing Alerts** (once per account). Billing metrics exist only in `us-east-1`.

```bash
# Create SNS topic and subscribe your email for alerts
TOPIC_ARN=$(aws sns create-topic \
  --region us-east-1 \
  --name predictify-alerts \
  --query "TopicArn" \
  --output text)

aws sns subscribe \
  --region us-east-1 \
  --topic-arn "$TOPIC_ARN" \
  --protocol email \
  --notification-endpoint "you@example.com"
# Confirm the subscription email sent by AWS SNS.

# Billing alarm: notify if estimated monthly charges exceed $20 USD
aws cloudwatch put-metric-alarm \
  --region us-east-1 \
  --alarm-name "Predictify-Monthly-Billing-Over-20USD" \
  --alarm-description "Alert when estimated AWS charges exceed $20 USD" \
  --metric-name EstimatedCharges \
  --namespace AWS/Billing \
  --statistic Maximum \
  --period 21600 \
  --evaluation-periods 1 \
  --threshold 20 \
  --comparison-operator GreaterThanThreshold \
  --dimensions Name=Currency,Value=USD \
  --alarm-actions "$TOPIC_ARN"

# EC2 status check alarm: notify if instance fails system/instance checks
aws cloudwatch put-metric-alarm \
  --region us-east-1 \
  --alarm-name "Predictify-EC2-StatusCheckFailed" \
  --alarm-description "Alert if EC2 instance status check fails" \
  --metric-name StatusCheckFailed \
  --namespace AWS/EC2 \
  --statistic Maximum \
  --period 60 \
  --evaluation-periods 2 \
  --threshold 1 \
  --comparison-operator GreaterThanOrEqualToThreshold \
  --dimensions Name=InstanceId,Value="$INSTANCE_ID" \
  --alarm-actions "$TOPIC_ARN"
```
