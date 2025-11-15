#!/bin/bash

# C.O.N.N.E.C.T Security Setup Script
# This script helps you set up secure environment variables

echo "🔒 C.O.N.N.E.C.T Security Setup"
echo "================================"

# Generate secure random values
SECRET_KEY=$(openssl rand -hex 32)
ADMIN_PASSWORD=$(openssl rand -base64 32)

echo ""
echo "Generated secure credentials:"
echo "============================="
echo "SECRET_KEY: $SECRET_KEY"
echo "ADMIN_PASSWORD: $ADMIN_PASSWORD"
echo ""

echo "To use these credentials, run:"
echo "=============================="
echo "export SECRET_KEY='$SECRET_KEY'"
echo "export ADMIN_EMAIL='admin@yourcompany.com'"
echo "export ADMIN_PASSWORD='$ADMIN_PASSWORD'"
echo "export FLASK_DEBUG='False'"
echo ""

echo "Or add them to your .env file:"
echo "=============================="
echo "SECRET_KEY=$SECRET_KEY"
echo "ADMIN_EMAIL=admin@yourcompany.com"
echo "ADMIN_PASSWORD=$ADMIN_PASSWORD"
echo "FLASK_DEBUG=False"
echo ""

echo "⚠️  IMPORTANT SECURITY NOTES:"
echo "============================="
echo "1. Never commit these values to version control"
echo "2. Use HTTPS in production"
echo "3. Rotate credentials regularly"
echo "4. Monitor access logs"
echo "5. Use a reverse proxy (nginx) in production"
echo ""

echo "✅ Security setup complete!"
