from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional, Any

from app.service.sam_segmentation_service import sam_segment_image

router = APIRouter(
    prefix="/sam_segmentation",
    tags=["sam_segmentation"],
)

class SegmentationRequest(BaseModel):
    # base64 encoded image string
    image: str 
    boxes: Optional[List[List[int]]] = None,
    # multimask_output: Optional[bool] = False

class SegmentationResponse(BaseModel):
    # base64 encoded mask strings
    # masks: List[str]
     masks: Any
    
@router.post("/segment", response_model=Any)
async def segment_image(request: SegmentationRequest):

    result = sam_segment_image(
        image=request.image,
        boxes=request.boxes,
    )

    return SegmentationResponse(masks=result)