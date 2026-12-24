# One-time bootstrap. Subsequent releases update only the image through OIDC.
param(
    [Parameter(Mandatory)][ValidatePattern('^telco-churn-[a-z0-9-]+$')][string]$Package,
    [Parameter(Mandatory)][ValidatePattern('^sha256:[a-f0-9]{64}$')][string]$Digest,
    [Parameter(Mandatory)][SecureString]$PullToken
)
$ErrorActionPreference = 'Stop'
$group = 'rg-telco-churn-mlops'
$name = 'ca-telco-churn-mlops'
$account = az account show -o json | ConvertFrom-Json
if ($account.name -ne 'Azure for Students' -or $account.state -ne 'Enabled') {
    throw 'Unexpected subscription'
}
$envId = az resource show -g $group -n cae-telco-churn-mlops --resource-type Microsoft.App/managedEnvironments --query id -o tsv
$principal = az identity show -g $group -n id-telco-github --query principalId -o tsv
$apps = az resource list -g $group --resource-type Microsoft.App/containerApps -o json
if (!$envId -or !$principal -or !$apps -or ($apps | ConvertFrom-Json)) {
    throw 'Missing infrastructure or an app already exists. Refusing to overwrite.'
}
$scope = "/subscriptions/$($account.id)/resourceGroups/$group/providers/Microsoft.App/containerApps/$name"
$probes = foreach ($type in 'Startup', 'Readiness', 'Liveness') {
    @{
        type = $type
        httpGet = @{ path = '/health'; port = 8000; scheme = 'HTTP' }
        periodSeconds = 10
        timeoutSeconds = 5
        failureThreshold = if ($type -eq 'Startup') { 30 } else { 5 }
    }
}
$settings = foreach ($key in 'WEB_CONCURRENCY','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS') {
    @{ name = $key; value = '1' }
}
$settings += @{ name = 'MODEL_URI'; value = 'model' }
$settings += @{ name = 'PORT'; value = '8000' }
$body = @{
    location = 'belgiumcentral'
    properties = @{
        managedEnvironmentId = $envId
        configuration = @{
            activeRevisionsMode = 'Single'
            ingress = @{ external = $true; allowInsecure = $false; targetPort = 8000; transport = 'auto' }
            registries = @(@{ server = 'ghcr.io'; username = 'nadasd'; passwordSecretRef = 'ghcr-read' })
            secrets = @(@{ name = 'ghcr-read'; value = [Net.NetworkCredential]::new('', $PullToken).Password })
        }
        template = @{
            containers = @(@{
                name = 'api'
                image = "ghcr.io/nadasd/${Package}@$Digest"
                resources = @{ cpu = 0.5; memory = '1Gi' }
                env = $settings
                probes = $probes
            })
            scale = @{ minReplicas = 0; maxReplicas = 1 }
        }
    }
}
$bearer = az account get-access-token --query accessToken -o tsv
if (!$bearer) { throw 'Azure authentication failed' }
try {
    $null = Invoke-RestMethod -Method Put -Uri "https://management.azure.com${scope}?api-version=2025-01-01" `
        -Headers @{ Authorization = "Bearer $bearer"; 'If-None-Match' = '*' } `
        -ContentType 'application/json' -Body ($body | ConvertTo-Json -Depth 16)
} catch {
    throw "Container App creation failed (HTTP $([int]$_.Exception.Response.StatusCode))"
} finally {
    $body = $null
    $bearer = $null
}
az role assignment create --role 'Container Apps Contributor' --assignee-object-id $principal `
    --assignee-principal-type ServicePrincipal --scope $scope --output none 2>$null
if ($LASTEXITCODE) { throw 'Check app-scoped deployment role assignment' }
