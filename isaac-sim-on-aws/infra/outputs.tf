output "instance_id" {
  description = "EC2 instance ID (null when enable_workstation = false)"
  value       = one(aws_instance.workstation[*].id)
}

output "public_ip" {
  description = "Public IP address (connect via https://<ip>:8443 for DCV). Null when enable_workstation = false."
  value       = one(aws_instance.workstation[*].public_ip)
}

output "dcv_url" {
  description = "DCV remote desktop URL (null when enable_workstation = false)"
  value       = var.enable_workstation ? "https://${one(aws_instance.workstation[*].public_ip)}:8443" : null
}

output "ssh_command" {
  description = "SSH command (null when enable_workstation = false)"
  value = var.enable_workstation ? (
    var.key_name != "" ? "ssh -i ${var.key_name}.pem ubuntu@${one(aws_instance.workstation[*].public_ip)}" : "Use SSM Session Manager"
  ) : null
}
