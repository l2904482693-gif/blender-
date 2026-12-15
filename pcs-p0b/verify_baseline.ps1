$ErrorActionPreference='Stop'
foreach($group in 'anim140','anim180','link170','link180'){
    $files=Get-ChildItem "$PSScriptRoot\..\baseline180\work\$group\*.png"
    $expected=if($group.StartsWith('anim')){48}else{72}
    if ($files.Count -ne $expected) {throw "Bad baseline $group"}
    foreach($item in $files){
        $new=Join-Path "$PSScriptRoot\work\$group" $item.Name
        if ((Get-FileHash -LiteralPath $item.FullName).Hash -ne (Get-FileHash -LiteralPath $new).Hash) {throw "Different $new"}
    }
    "$group $expected matched"
}
